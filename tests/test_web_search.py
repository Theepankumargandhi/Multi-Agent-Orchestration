"""Web search provider order, without the network."""

from datetime import datetime, timedelta, timezone

import pytest

from agent import tools

TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")
OLD = (datetime.now(timezone.utc) - timedelta(days=400)).strftime("%Y-%m-%d")


class FakeDDGS:
    """Records every news/text call; answers from a table keyed by (kind, backend)."""

    calls: list[tuple[str, str | None]] = []
    answers: dict[tuple[str, str | None], list[dict]] = {}

    def __init__(self, timeout=None):
        del timeout

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def _search(self, kind, query, **kwargs):
        del query
        backend = kwargs.get("backend")
        FakeDDGS.calls.append((kind, backend))
        rows = FakeDDGS.answers.get((kind, backend))
        if rows is None:
            raise RuntimeError("No results found.")
        return rows

    def news(self, query, **kwargs):
        return self._search("news", query, **kwargs)

    def text(self, query, **kwargs):
        return self._search("text", query, **kwargs)


class FakeResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        return self._body


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    FakeDDGS.calls = []
    FakeDDGS.answers = {}
    monkeypatch.setattr(tools, "DDGS", FakeDDGS)
    monkeypatch.setattr(tools, "WEB_CACHE_TTL_SECONDS", 0)
    monkeypatch.setattr(tools, "TAVILY_API_KEY", "")
    monkeypatch.setattr(tools, "WEB_FALLBACK_BACKENDS", "yahoo,google")
    monkeypatch.setattr(tools, "_get_web_search_wrapper", lambda: None)


def page(title, url, body, date=""):
    row = {"title": title, "href": url, "body": body}
    if date:
        row["date"] = date
    return row


def test_factual_question_searches_web_pages_before_news():
    FakeDDGS.answers[("text", None)] = [
        page(
            "Lisbon - Wikipedia",
            "https://en.wikipedia.org/wiki/Lisbon",
            "Lisbon has a population of 567,131.",
        )
    ]
    FakeDDGS.answers[("news", None)] = [
        page("Lisbon rally", "https://news.example.com/a", "Thousands rallied in Lisbon.", TODAY)
    ]

    text, meta = tools.perform_web_search("population of Lisbon", return_meta=True)

    assert FakeDDGS.calls == [("text", None)]
    assert "wikipedia.org" in text and "rallied" not in text
    assert meta["source"] == "web_live"


def test_recent_question_searches_news_first():
    FakeDDGS.answers[("news", None)] = [
        page("ECB holds rates", "https://news.example.com/ecb", "The ECB held its interest rates.", TODAY)
    ]

    text = tools.perform_web_search("ECB interest rate decision", recency_days=14)

    assert FakeDDGS.calls[0] == ("news", None)
    assert "ECB holds rates" in text


def test_other_backends_are_tried_when_the_first_returns_nothing():
    FakeDDGS.answers[("text", "yahoo,google")] = [
        page("Chroma docs", "https://docs.trychroma.com/bm25", "Chroma supports BM25 hybrid search.")
    ]

    text = tools.perform_web_search("chromadb hybrid search BM25")

    assert FakeDDGS.calls == [("text", None), ("text", "yahoo,google")]
    assert "docs.trychroma.com" in text


def test_factual_question_uses_news_only_after_every_web_backend():
    FakeDDGS.answers[("news", None)] = [
        page(
            "AI Act explainer",
            "https://news.example.com/ai-act",
            "The AI Act obligations start in August.",
            TODAY,
        )
    ]

    text = tools.perform_web_search("AI Act obligations date")

    assert FakeDDGS.calls == [("text", None), ("text", "yahoo,google"), ("news", None)]
    assert "news.example.com" in text


def test_web_pages_keep_relevance_order_not_date_order():
    FakeDDGS.answers[("text", None)] = [
        page(
            "Python downloads", "https://www.python.org/downloads/", "The latest Python release is 3.15.", OLD
        ),
        page("Unrelated Python post", "https://blog.example.com/x", "Python snakes at the zoo.", TODAY),
    ]

    text = tools.perform_web_search("latest Python release")

    assert text.index("python.org") < text.index("blog.example.com")


def test_tavily_is_used_first_when_a_key_is_set(monkeypatch):
    sent = {}

    def fake_post(url, json, headers, timeout):
        sent.update(url=url, json=json, headers=headers, timeout=timeout)
        return FakeResponse(
            200,
            {
                "results": [
                    {
                        "title": "ECB keeps rates on hold",
                        "url": "https://www.ecb.europa.eu/press/pr/2026/html/index.en.html",
                        "content": "The Governing Council decided to keep the three key ECB interest rates unchanged.",
                        "published_date": TODAY,
                    }
                ]
            },
        )

    monkeypatch.setattr(tools, "TAVILY_API_KEY", "tvly-test-key")
    monkeypatch.setattr("requests.post", fake_post)

    text, meta = tools.perform_web_search("ECB interest rate decision", recency_days=14, return_meta=True)

    assert meta["source"] == "tavily"
    assert FakeDDGS.calls == []
    assert "ecb.europa.eu" in text and "Governing Council" in text
    assert sent["json"]["topic"] == "news" and sent["json"]["days"] == 14
    assert sent["headers"]["Authorization"] == "Bearer tvly-test-key"


def test_general_questions_ask_tavily_for_general_results(monkeypatch):
    sent = {}

    def fake_post(url, json, headers, timeout):
        sent.update(json=json)
        return FakeResponse(
            200,
            {
                "results": [
                    {
                        "title": "Lisbon",
                        "url": "https://en.wikipedia.org/wiki/Lisbon",
                        "content": "Lisbon population 567,131.",
                    }
                ]
            },
        )

    monkeypatch.setattr(tools, "TAVILY_API_KEY", "tvly-test-key")
    monkeypatch.setattr("requests.post", fake_post)

    tools.perform_web_search("population of Lisbon")

    assert sent["json"]["topic"] == "general" and "days" not in sent["json"]


def test_tavily_failure_falls_back_without_leaking_the_key(monkeypatch):
    monkeypatch.setattr(tools, "TAVILY_API_KEY", "tvly-secret-value")
    monkeypatch.setattr("requests.post", lambda *a, **k: FakeResponse(432, {"detail": "usage limit"}))
    FakeDDGS.answers[("text", None)] = [
        page("Lisbon - Wikipedia", "https://en.wikipedia.org/wiki/Lisbon", "Lisbon population 567,131.")
    ]

    text, meta = tools.perform_web_search("population of Lisbon", return_meta=True)

    assert meta["source"] == "web_live" and "wikipedia.org" in text


def test_failure_message_names_providers_but_never_the_key(monkeypatch):
    monkeypatch.setattr(tools, "TAVILY_API_KEY", "tvly-secret-value")
    monkeypatch.setattr("requests.post", lambda *a, **k: FakeResponse(401, {"detail": "bad key"}))

    text, meta = tools.perform_web_search("population of Lisbon", return_meta=True)

    assert meta["source"] == "web_failure"
    assert text.startswith("Web retrieval failed: tavily: HTTP 401")
    assert "tvly-secret-value" not in text
