import hashlib
import json
import math
import os
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable
from urllib.parse import urlparse

import numexpr
from langchain_core.tools import tool

try:
    from ddgs import DDGS
except ImportError:  # Backward-compatible local environments.
    from duckduckgo_search import DDGS  # type: ignore[no-redef]

_web_search_wrapper: Any | None | bool = None

_QUERY_STOPWORDS = {
    "a", "an", "the", "and", "or", "to", "for", "of", "in", "on", "at", "by", "with",
    "about", "from", "into", "is", "are", "be", "was", "were", "as", "that", "this",
    "latest", "recent", "current", "news", "update", "updates", "headline", "headlines",
    "today", "now", "week", "weekly", "month", "monthly", "year", "daily", "past", "last",
    "only", "include", "including", "sources", "source", "days", "day",
}
WEB_CACHE_TTL_SECONDS = int(os.getenv("WEB_CACHE_TTL_SECONDS", "300"))
WEB_CACHE_MAX_ENTRIES = max(10, int(os.getenv("WEB_CACHE_MAX_ENTRIES", "1000")))
CACHE_USE_REDIS = os.getenv("CACHE_USE_REDIS", "false").strip().lower() in {"1", "true", "yes", "on"}
REDIS_URL = os.getenv("REDIS_URL", "").strip()
_WEB_SEARCH_CACHE: dict[tuple[Any, ...], tuple[float, str]] = {}
_redis_client = None
_redis_disabled = False


def _get_web_search_wrapper():
    global _web_search_wrapper
    if _web_search_wrapper is False:
        return None
    if _web_search_wrapper is not None:
        return _web_search_wrapper
    try:
        from langchain_community.tools import DuckDuckGoSearchResults

        _web_search_wrapper = DuckDuckGoSearchResults()
        return _web_search_wrapper
    except Exception:
        _web_search_wrapper = False
        return None


def _get_redis_client():
    global _redis_client, _redis_disabled
    if _redis_disabled or not CACHE_USE_REDIS or not REDIS_URL:
        return None
    if _redis_client is not None:
        return _redis_client
    try:
        import redis  # type: ignore

        _redis_client = redis.Redis.from_url(
            REDIS_URL, decode_responses=True, socket_connect_timeout=2.0, socket_timeout=2.0
        )
        # lightweight health check on first use
        _redis_client.ping()
        return _redis_client
    except Exception:
        _redis_disabled = True
        _redis_client = None
        return None


def _redis_key(prefix: str, cache_key: tuple[Any, ...]) -> str:
    payload = json.dumps(cache_key, sort_keys=True, default=str)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{prefix}:{digest}"


def _cache_get_web(cache_key: tuple[Any, ...]) -> tuple[str | None, str | None]:
    ttl = max(0, WEB_CACHE_TTL_SECONDS)
    if ttl <= 0:
        return None, None

    client = _get_redis_client()
    if client is not None:
        try:
            value = client.get(_redis_key("web_search", cache_key))
            if isinstance(value, str) and value:
                return value, "redis"
        except Exception:
            pass

    cached = _WEB_SEARCH_CACHE.get(cache_key)
    if cached and (time.time() - cached[0]) <= ttl:
        return cached[1], "memory"
    return None, None


def _cache_set_web(cache_key: tuple[Any, ...], value: str) -> None:
    ttl = max(0, WEB_CACHE_TTL_SECONDS)
    if ttl <= 0:
        return
    if len(_WEB_SEARCH_CACHE) >= WEB_CACHE_MAX_ENTRIES:
        oldest_key = min(_WEB_SEARCH_CACHE, key=lambda key: _WEB_SEARCH_CACHE[key][0])
        _WEB_SEARCH_CACHE.pop(oldest_key, None)
    _WEB_SEARCH_CACHE[cache_key] = (time.time(), value)

    client = _get_redis_client()
    if client is not None:
        try:
            client.setex(_redis_key("web_search", cache_key), ttl, value)
        except Exception:
            pass


def _timelimit_for_days(recency_days: int | None) -> str | None:
    if recency_days is None or recency_days <= 0:
        return None
    if recency_days <= 1:
        return "d"
    if recency_days <= 7:
        return "w"
    if recency_days <= 31:
        return "m"
    return "y"


def _parse_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        except Exception:
            return None

    text = str(value).strip()
    if not text:
        return None

    iso_candidate = text.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso_candidate)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        pass

    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%d %b %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except Exception:
            continue

    month_with_day = re.search(
        r"\b("
        r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
        r")\s+(\d{1,2})(?:,\s*(\d{4}))?\b",
        text,
        flags=re.IGNORECASE,
    )
    if month_with_day:
        month_text = month_with_day.group(1).title()
        day = int(month_with_day.group(2))
        year = int(month_with_day.group(3)) if month_with_day.group(3) else datetime.now(timezone.utc).year
        for fmt in ("%b %d %Y", "%B %d %Y"):
            try:
                return datetime.strptime(f"{month_text} {day} {year}", fmt).replace(tzinfo=timezone.utc)
            except Exception:
                continue

    match = re.search(r"(\d{4}-\d{2}-\d{2})", text)
    if match:
        try:
            return datetime.strptime(match.group(1), "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except Exception:
            return None
    return None


def _result_datetime(item: dict[str, Any]) -> datetime | None:
    for key in ("date", "datetime", "published", "published_date", "publishedAt", "time"):
        if key in item:
            dt = _parse_datetime(item.get(key))
            if dt:
                return dt

    # Some providers only include publish date inside snippets/title text.
    for key in ("snippet", "body", "title"):
        if key in item:
            dt = _parse_datetime(item.get(key))
            if dt:
                return dt
    return None


def _extract_query_terms(query: str) -> list[str]:
    raw_tokens = re.findall(r"[a-z0-9]+", (query or "").lower())
    tokens: list[str] = []
    seen: set[str] = set()
    for token in raw_tokens:
        if token in _QUERY_STOPWORDS:
            continue
        if len(token) == 1 and token not in {"x", "y"}:
            continue
        if token not in seen:
            seen.add(token)
            tokens.append(token)
    return tokens


def _contains_token(text: str, token: str) -> bool:
    if token == "ai":
        return bool(re.search(r"\b(ai|a\.i\.|artificial intelligence)\b", text))
    return bool(re.search(rf"\b{re.escape(token)}\b", text))


def _relevance_score(item: dict[str, Any], query_terms: list[str]) -> int:
    haystack = " ".join(
        [
            str(item.get("title") or ""),
            str(item.get("body") or ""),
            str(item.get("snippet") or ""),
        ]
    ).lower()
    if not haystack:
        return 0

    hits = 0
    for term in query_terms:
        if _contains_token(haystack, term):
            hits += 1
    return hits


def _filter_by_relevance(
    items: list[dict[str, Any]],
    relevance_query: str,
    strict: bool,
) -> list[dict[str, Any]]:
    query_terms = _extract_query_terms(relevance_query)
    if not query_terms:
        return items

    min_hits = 1
    if strict and len(query_terms) >= 2:
        min_hits = 2

    def score_with_threshold(required_hits: int) -> list[tuple[int, dict[str, Any]]]:
        scored_local: list[tuple[int, dict[str, Any]]] = []
        for item in items:
            score = _relevance_score(item, query_terms)
            if score >= required_hits:
                scored_local.append((score, item))
        return scored_local

    scored = score_with_threshold(min_hits)
    if not scored and strict and min_hits > 1:
        scored = score_with_threshold(1)

    if not scored:
        return []

    scored.sort(key=lambda row: row[0], reverse=True)
    return [item for _, item in scored]


def _sort_by_freshness(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    floor = datetime(1970, 1, 1, tzinfo=timezone.utc)
    return sorted(items, key=lambda item: _result_datetime(item) or floor, reverse=True)


def _filter_by_recency(
    items: list[dict[str, Any]],
    recency_days: int | None,
    require_dated: bool,
) -> list[dict[str, Any]]:
    if recency_days is None or recency_days <= 0:
        return items

    cutoff = datetime.now(timezone.utc) - timedelta(days=recency_days)
    filtered: list[dict[str, Any]] = []
    for item in items:
        dt = _result_datetime(item)
        if dt is None:
            if not require_dated:
                filtered.append(item)
            continue
        if dt >= cutoff:
            filtered.append(item)
    return filtered


def _normalize_results(items: Iterable[dict[str, Any]], max_results: int = 5) -> str:
    lines = []
    for i, item in enumerate(items):
        if i >= max_results:
            break
        title = re.sub(r"[\r\n]+", " ", (item.get("title") or "").strip())[:240]
        href = (item.get("href") or item.get("url") or "").strip()
        parsed_url = urlparse(href)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            href = ""
        snippet = re.sub(
            r"[\r\n]+", " ", (item.get("body") or item.get("snippet") or "").strip()
        )[:1200]
        published_at = _result_datetime(item)
        if not (title or href or snippet):
            continue
        if published_at:
            published_line = published_at.astimezone(timezone.utc).strftime("%Y-%m-%d")
            lines.append(f"- {title}\n  Link: {href}\n  Date: {published_line}\n  Snippet: {snippet}")
        else:
            lines.append(f"- {title}\n  Link: {href}\n  Snippet: {snippet}")
    return "\n".join(lines)


TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
TAVILY_SEARCH_URL = os.getenv("TAVILY_SEARCH_URL", "https://api.tavily.com/search").strip()
TAVILY_TIMEOUT_SECONDS = float(os.getenv("TAVILY_TIMEOUT_SECONDS", "15"))
# Free search backends block automated clients unpredictably; when the first
# choice returns nothing, these are tried together before giving up.
WEB_FALLBACK_BACKENDS = os.getenv("WEB_FALLBACK_BACKENDS", "yahoo,google,bing,brave").strip()


def _tavily_search(query: str, max_results: int, recency_days: int | None) -> list[dict[str, Any]]:
    """Search with Tavily, an API built for agents. Results use the DuckDuckGo field names."""
    import requests

    payload: dict[str, Any] = {
        "query": query[:400],
        "max_results": max(1, min(int(max_results), 20)),
        "search_depth": "basic",
        "topic": "news" if recency_days else "general",
    }
    if recency_days:
        payload["days"] = int(recency_days)
    response = requests.post(
        TAVILY_SEARCH_URL,
        json=payload,
        headers={"Authorization": f"Bearer {TAVILY_API_KEY}"},
        timeout=TAVILY_TIMEOUT_SECONDS,
    )
    if response.status_code != 200:
        # Never echo the request: it carries the key.
        raise RuntimeError(f"HTTP {response.status_code}")
    rows = (response.json() or {}).get("results") or []
    return [
        {
            "title": row.get("title") or "",
            "href": row.get("url") or "",
            "body": row.get("content") or "",
            "date": row.get("published_date") or "",
        }
        for row in rows
        if isinstance(row, dict)
    ]


def _ddg_search(
    kind: str,
    query: str,
    max_results: int,
    timelimit: str | None = None,
    backend: str | None = None,
) -> list[dict[str, Any]]:
    """One DuckDuckGo-library call: kind is "news" or "text"."""
    kwargs: dict[str, Any] = {"max_results": max_results}
    if timelimit:
        kwargs["timelimit"] = timelimit
    if backend:
        kwargs["backend"] = backend
    with DDGS(timeout=20) as ddgs:
        search = ddgs.news if kind == "news" else ddgs.text
        try:
            return list(search(query, **kwargs))
        except TypeError:
            kwargs.pop("timelimit", None)
            kwargs.pop("backend", None)
            return list(search(query, **kwargs))


def perform_web_search(
    query: str,
    max_results: int = 5,
    recency_days: int | None = None,
    relevance_query: str | None = None,
    return_meta: bool = False,
) -> str | tuple[str, dict[str, Any]]:
    """
    Search the web and return results as "- title / Link / Date / Snippet" blocks.

    Order:
    1) Tavily, when TAVILY_API_KEY is set
    2) DuckDuckGo-library searches: web pages first for factual questions, news
       first when the question asks for a recent period; a second try on other
       backends when the first returns nothing
    3) Recent questions with nothing in the period: the freshest relevant results
    4) LangChain DuckDuckGoSearchResults wrapper
    """
    q = (query or "").strip()
    if not q:
        return "Web retrieval failed: empty query."

    cache_key = (
        q.lower(),
        int(max_results),
        int(recency_days or 0),
        (relevance_query or "").strip().lower(),
    )
    cached_value, cached_backend = _cache_get_web(cache_key)
    if cached_value is not None:
        meta = {"cache_hit": True, "cache_backend": cached_backend or "unknown", "source": "web_cache"}
        return (cached_value, meta) if return_meta else cached_value

    errors: list[str] = []
    timelimit = _timelimit_for_days(recency_days)
    topic_query = (relevance_query or q).strip()

    def finish(items: list[dict[str, Any]], source: str, *, require_dated: bool, strict: bool):
        kept = _filter_by_recency(items, recency_days, require_dated=require_dated)
        kept = _filter_by_relevance(kept, relevance_query=topic_query, strict=strict)
        if recency_days:
            kept = _sort_by_freshness(kept)
        formatted = _normalize_results(kept, max_results=max_results)
        if not formatted:
            return None
        _cache_set_web(cache_key, formatted)
        meta = {"cache_hit": False, "cache_backend": "none", "source": source}
        return (formatted, meta) if return_meta else formatted

    if TAVILY_API_KEY:
        try:
            result = finish(
                _tavily_search(q, max_results, recency_days),
                "tavily",
                require_dated=False,
                strict=False,
            )
            if result is not None:
                return result
            errors.append("tavily: no relevant results")
        except Exception as e:
            errors.append(f"tavily: {e}")

    # A factual question ("population of Lisbon") wants reference pages, not
    # whatever news mentions its words; a recent-period question wants news.
    text_attempts: list[tuple[str, str | None]] = [("text", None)]
    if WEB_FALLBACK_BACKENDS:
        text_attempts.append(("text", WEB_FALLBACK_BACKENDS))
    attempts = [("news", None), *text_attempts] if recency_days else [*text_attempts, ("news", None)]
    for kind, backend in attempts:
        label = f"ddg.{kind}" + (f"[{backend}]" if backend else "")
        try:
            items = _ddg_search(kind, q, max_results, timelimit, backend)
        except Exception as e:
            errors.append(f"{label}: {e}")
            continue
        result = finish(items, "web_live", require_dated=bool(recency_days), strict=bool(recency_days))
        if result is not None:
            return result
        errors.append(
            f"{label}: no results within last {recency_days} days"
            if recency_days
            else f"{label}: no topical results matching query terms"
        )

    # If strict recency produced nothing, relax to "freshest available relevant".
    if recency_days:
        for kind in ("news", "text"):
            try:
                items = _ddg_search(kind, q, max(max_results * 3, 15))
            except Exception as e:
                errors.append(f"ddg.{kind}.relaxed: {e}")
                continue
            result = finish(items, "web_live_relaxed", require_dated=False, strict=False)
            if result is not None:
                return result
            errors.append(f"ddg.{kind}: no relevant results after relaxed recency fallback")

    # Last resort: the LangChain wrapper.
    try:
        web_search = _get_web_search_wrapper()
        if web_search is None:
            errors.append("langchain.ddg: wrapper unavailable in current environment")
        else:
            raw = web_search.invoke(q)
            raw_text = str(raw).strip() if raw else ""
            if raw_text:
                # Only trust this fallback if it contains at least one URL.
                if re.search(r"https?://", raw_text):
                    _cache_set_web(cache_key, raw_text)
                    meta = {"cache_hit": False, "cache_backend": "none", "source": "web_wrapper_fallback"}
                    return (raw_text, meta) if return_meta else raw_text
                errors.append("langchain.ddg: returned content without URLs")
    except Exception as e:
        errors.append(f"langchain.ddg: {e}")

    failure = "Web retrieval failed: " + " | ".join(errors[:3])
    # Do not poison the normal cache with transient provider failures.
    meta = {"cache_hit": False, "cache_backend": "none", "source": "web_failure"}
    return (failure, meta) if return_meta else failure

@tool
def calculator(expression: str) -> str:
    """Calculates a math expression using numexpr.
    
    Useful for when you need to answer questions about math using numexpr.
    This tool is only for math questions and nothing else. Only input
    math expressions.

    Args:
        expression (str): A valid numexpr formatted math expression.

    Returns:
        str: The result of the math expression.
    """

    try:
        local_dict = {"pi": math.pi, "e": math.e}
        output = str(
            numexpr.evaluate(
                expression.strip(),
                global_dict={},  # restrict access to globals
                local_dict=local_dict,  # add common mathematical functions
            )
        )
        return re.sub(r"^\[|\]$", "", output)
    except Exception as e:
        raise ValueError(
            f'calculator("{expression}") raised error: {e}.'
            " Please try again with a valid numerical expression"
        )
