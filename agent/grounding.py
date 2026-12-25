"""Claim-level grounding verification and fail-closed answer repair."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import re
from collections import Counter
from dataclasses import replace
from typing import Literal, Mapping

from pydantic import BaseModel, Field

from agent.meaning import EvidenceSentence, MeaningCheck, Opinion

logger = logging.getLogger(__name__)

GroundingAction = Literal["pass", "repair", "abstain", "not_required"]

_URL_RE = re.compile(r"https?://[^\s)\]>]+")
_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\((https?://[^)]+)\)")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
# A piece never ends on a bare list number ("2.") or an abbreviation ("e.g.", "vs."): split there,
# repair kept the orphaned "2." after dropping its claim, and "vs." cut a claim in half.
_JOINS_NEXT_RE = re.compile(r"^\s*(?:\d+[.)]|[-*+])\s*$|\b(?:e\.g|i\.e|vs|cf)\.\s*$", re.I)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were",
    "will", "with", "you", "your",
}
_HIGH_RISK_RE = re.compile(
    r"(?i)(?:\b\d+(?:\.\d+)?%?\b|\$\s*\d|\b(?:today|currently|latest|always|never|"
    r"guaranteed|approved|certified|safe|vulnerable|legal|medical|diagnos|dose|revenue)\b)"
)
_NON_CLAIM_PREFIXES = (
    "sources:",
    "source:",
    "please ",
    "try ",
    "i could not",
    "i couldn't",
    "i cannot",
    "i don't have enough verified evidence",
)
# Includes words that negate by meaning: "insufficiently independent" ~ "not independent".
_NEGATION_CUES = {
    "not", "no", "never", "neither", "nor", "none", "cannot", "without",
    "insufficient", "insufficiently", "lack", "lacks", "lacking", "unable", "missing", "absent",
}
# Words skipped when finding what a negation governs, as in "is not even available".
_NEGATION_FILLERS = _STOP_WORDS | {
    "be", "been", "being", "do", "does", "did", "had", "can", "could", "would", "should",
    "may", "might", "must", "ever", "even", "yet", "any", "also", "always", "only",
}
_PRONOUNS = {"he", "she", "they", "them", "its", "their", "which", "instead", "rather", "actually"}
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
# Citation markers and retrieval metadata carry page numbers and scores, not facts:
# "\u3010source=README.md, page=22\u3011" and "source=x, page=3, fused=0.03, bm25=6.6:".
_CITATION_MARKER_RE = re.compile(r"\u3010[^\u3011]*\u3011|\b(?:source|page|fused|bm25|vector|relevance|distance)=[^\s,:]+[,:]?")
# Clause boundaries; "1,000" and "10:30" stay intact.
_CLAUSE_RE = re.compile(r"[,;]\s+|:\s+|\s+(?:but|while|whereas|although|though|however)\s+", re.I)
_AND_RE = re.compile(r"\s+and\s+", re.I)
# A claim that uses one side while the matching evidence uses only the other
# side states the opposite of that evidence.
_OPPOSITE_FAMILIES = (
    ({"rise", "rises", "rose", "risen", "rising", "increase", "increases", "increased", "grow", "grew",
      "grown", "higher"},
     {"fall", "falls", "fell", "fallen", "falling", "decrease", "decreases", "decreased", "decline",
      "declined", "drop", "dropped", "dip", "dipped", "shrink", "shrank", "shrunk", "lower"}),
    ({"profit", "surplus"}, {"loss", "deficit"}),
    ({"pass", "passes", "passed", "succeeded", "succeeds"}, {"fail", "fails", "failed"}),
    ({"enable", "enables", "enabled"}, {"disable", "disables", "disabled"}),
    ({"available"}, {"unavailable"}),
    ({"supported"}, {"unsupported"}),
    ({"allowed"}, {"blocked", "forbidden", "disallowed"}),
    ({"valid"}, {"invalid"}),
    ({"safe"}, {"unsafe"}),
    ({"secure"}, {"insecure"}),
    ({"true"}, {"false"}),
    ({"accepted", "approved"}, {"rejected", "denied"}),
)
_POLARITY_WORDS = {word for left, right in _OPPOSITE_FAMILIES for word in left | right} | {
    "not", "no", "never", "neither", "nor", "none", "cannot", "without",
}


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()


def _fingerprint(value: object, key: bytes | None = None) -> str:
    payload = _canonical(value)
    return (
        hmac.new(key, payload, hashlib.sha256).hexdigest()
        if key
        else hashlib.sha256(payload).hexdigest()
    )


def _tokens(value: str) -> list[str]:
    return [item for item in _TOKEN_RE.findall(value.casefold()) if item not in _STOP_WORDS]


def _features(value: str) -> dict[int, float]:
    tokens = _tokens(value)
    features = tokens + [f"{left}:{right}" for left, right in zip(tokens, tokens[1:])]
    counts: Counter[int] = Counter()
    for feature in features:
        index = int.from_bytes(hashlib.sha256(feature.encode()).digest()[:4], "big") % 512
        counts[index] += 1
    norm = math.sqrt(sum(count * count for count in counts.values())) or 1
    return {index: count / norm for index, count in counts.items()}


def _cosine(left: dict[int, float], right: dict[int, float]) -> float:
    return sum(value * right.get(index, 0) for index, value in left.items())


def _content_tokens(value: str) -> set[str]:
    # "s" and "t" are what is left of "Tidewater's" and "didn't".
    return {
        item for item in _tokens(value)
        if not item.isdigit() and item not in _POLARITY_WORDS and item not in {"s", "t"}
    }


# Models group digits with spaces ("10 485 760 bytes"), which read as three numbers. Join thin or
# no-break spaces, and plain spaces only with two or more groups, so "page 3 100 people" stays apart.
_GROUPED_NUMBER_RE = re.compile(r"\b\d{1,3}(?:[\u00a0\u202f\u2009]\d{3})+\b|\b\d{1,3}(?: \d{3}){2,}\b")


_BYTES_RE = re.compile(r"bytes?(?![a-z])", re.I)


def _numbers(value: str) -> set[str]:
    value = _GROUPED_NUMBER_RE.sub(lambda match: re.sub(r"\D", "", match.group()), _URL_RE.sub(" ", value))
    numbers = {item.replace(",", "") for item in _NUMBER_RE.findall(value)}
    # A size in bytes is also that size in MB or GB: `MAX_UPLOAD_BYTES` `10485760` states "10 MB".
    if _BYTES_RE.search(value):
        for item in list(numbers):
            if item.isdigit() and int(item) >= 1 << 20:
                numbers |= {str(int(item) // unit) for unit in (1 << 20, 1 << 30, 10**6, 10**9) if int(item) % unit == 0}
    return numbers


# A figure the evidence does not state may still follow from two it does: "up 0.48 million" from
# 4.82 and 4.34. Each kind of arithmetic counts only when the clause says it did that arithmetic,
# so a wrong figure cannot pass by matching some combination of unrelated numbers.
_CHANGE_CUE_RE = re.compile(
    r"\b(?:up|down|rose|risen|rise|rises|rising|fell|fallen|fall|falls|grew|grown|growth|"
    r"increase[sd]?|decrease[sd]?|declined?|dropped|gained?|lost|more|less|fewer|higher|lower|"
    r"difference|gap|changed?|total(?:led|ling)?|combined|together|altogether|sum|plus|minus)\b",
    re.I,
)
_PERCENT_CUE_RE = re.compile(r"%|\bper ?cent\b", re.I)
_RATIO_CUE_RE = re.compile(r"\b(?:times|ratio|fold)\b", re.I)
_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")
_PERCENT_NUMBER_RE = re.compile(r"(\d+(?:[.,]\d+)*)\s*(?:%|per ?cent\b|percentage points?\b)", re.I)


def _percent_numbers(text: str) -> set[str]:
    return {item.replace(",", "") for item in _PERCENT_NUMBER_RE.findall(_URL_RE.sub(" ", text))}


def _derived_numbers(numbers: set[str], operands: set[str], percents: set[str], text: str) -> set[str]:
    """The numbers in a clause that are a sum, difference, percentage or ratio of two evidence numbers.

    Units stay apart: a percentage is a change or share of two amounts, or the sum or difference of
    two percentages; an amount is the sum, difference or ratio of two amounts. A result matches at
    the precision the clause states it: "0.48" and "about 0.5" for 0.48, "11%" for 11.06%. Years are
    never operands, so "2025 - 2024" explains nothing.
    """
    change, percent, ratio = (bool(cue.search(text)) for cue in (_CHANGE_CUE_RE, _PERCENT_CUE_RE, _RATIO_CUE_RE))
    if not (change or percent or ratio):
        return set()
    usable = sorted(item for item in operands if not _YEAR_RE.match(item))
    amounts = [float(item) for item in usable if item not in percents][:12]
    shares = [float(item) for item in usable if item in percents][:12]
    claim_percents = _percent_numbers(text)
    derived: set[str] = set()
    for number in numbers - operands:
        target = float(number)
        if _YEAR_RE.match(number) or target <= 0:
            continue
        places = len(number.split(".", 1)[1]) if "." in number else 0
        candidates: list[float] = []
        if number in claim_percents:
            for i, a in enumerate(amounts):
                for j, b in enumerate(amounts):
                    if i != j and b:
                        candidates += [(a - b) / b * 100, a / b * 100]
            if change:
                for i, a in enumerate(shares):
                    for j, b in enumerate(shares):
                        if i != j:
                            candidates += [a + b, a - b]
        else:
            for i, a in enumerate(amounts):
                for j, b in enumerate(amounts):
                    if i == j:
                        continue
                    if change:
                        candidates += [a + b, a - b]
                    if ratio and b:
                        candidates.append(a / b)
        if any(value > 0 and round(value, places) == round(target, places) for value in candidates):
            derived.add(number)
    return derived


def _clauses(text: str) -> list[str]:
    """The statements in a sentence; what happened and the reason given for it are separate ones."""
    parts = [side for item in _CLAUSE_RE.split(text) for side in _REASON_RE.split(item)]
    return [item for item in parts if item and item.strip()]


def _stem(word: str) -> str:
    # Enough to match "use"/"uses"/"used" and "store"/"stored"/"storing".
    if len(word) > 3:
        for suffix in ("ing", "ed", "es", "s"):
            if word.endswith(suffix) and not word.endswith("ss") and len(word) - len(suffix) >= 2:
                word = word[: -len(suffix)]
                break
    return word[:-1] if len(word) >= 3 and word.endswith("e") else word


def _negation_words(text: str) -> list[str]:
    """The words of a text, with every way of negating written as one of _NEGATION_CUES."""
    normalized = re.sub(r"n't\b", " not", text.casefold().replace(chr(0x2019), "'"))
    normalized = re.sub(r"\bfail(?:s|ed)? to\b", "not", normalized)  # "failed to restore" = did not restore
    # "Not allowed without approval" says approval is needed: the two negations cancel out.
    return _TOKEN_RE.findall(re.sub(r"\bnot\b([^.;]*?)\bwithout\b", r"\1", normalized))


# A negation reaches no further than its own part of a sentence: "the other is not, and the
# negation governs" does not negate "negation", and "the sentence lacks while it states" not "while".
_SCOPE_BREAK_RE = re.compile(r"[,;:()\[\]\"\u201c\u201d]|\s[-\u2013\u2014]\s")
_SCOPE_END_WORDS = {"while", "whereas", "but", "although", "though", "however", "yet", "unless", "if", "when"}


def _negation(text: str) -> tuple[bool, set[str]]:
    """Return whether text contains a negation and the words its negations govern."""
    negated, governed = False, set()
    for scope in _SCOPE_BREAK_RE.split(text):
        words = _negation_words(scope)
        for index, word in enumerate(words):
            # "not only enabled" states that it is enabled.
            if word not in _NEGATION_CUES or words[index + 1:index + 2] == ["only"]:
                continue
            negated = True
            for following in words[index + 1:index + 4]:
                if following in _SCOPE_END_WORDS:
                    break
                if following not in _NEGATION_FILLERS and following not in _NEGATION_CUES:
                    governed.add(following)
                    break
    return negated, governed


def _best_match(content: set[str], candidates: list[str]) -> tuple[str, float]:
    return max(
        ((item, len(content & _content_tokens(item)) / len(content)) for item in candidates),
        key=lambda pair: pair[1],
        default=("", 0.0),
    )


def _side_numbers_match(side: str, evidence_sentences: list[str], derived: set[str] = frozenset()) -> bool:
    numbers = _numbers(side) - derived
    if not numbers:
        return True
    content = _content_tokens(side)
    sentence, overlap = _best_match(content, evidence_sentences) if content else ("", 0.0)
    return overlap >= 0.5 and numbers <= _numbers(sentence)


def _numbers_stated(part: str, sentences: list[str], derived: set[str] = frozenset()) -> bool:
    """Whether some sentence about the same subject states every number in the part."""
    numbers, content = _numbers(part) - derived, _content_tokens(part)
    return bool(numbers and content) and any(
        len(content & _content_tokens(sentence)) / len(content) >= 0.5 and numbers <= _numbers(sentence)
        for sentence in sentences
    )


# "Not accepted above 5 MB" sets a limit; it does not just deny a figure.
_LIMIT_RE = re.compile(
    r"\b(?:above|over|under|below|beyond|until|before|after|more|less|fewer|least|most|than|exceeds?|up to)\b", re.I
)


def _denies_another_value(part: str, sentence: str, next_part: str) -> bool:
    """Whether a negated part only rules out something the evidence does not say either.

    "Backups are not kept for 7 days" agrees with "kept for 35 days", and "not stored in Germany;
    they are stored in Oslo" with "stored in Oslo". A word instead of a figure needs the second half:
    "not available on weekends" alone could be an invented exception to "available".
    """
    if not _negation(part)[0] or _negation(sentence)[0]:
        return False
    if _numbers(part) - _numbers(sentence) and not _LIMIT_RE.search(part):
        return True
    words = _content_tokens(sentence)
    follow = _content_tokens(next_part)
    return bool(
        _content_tokens(part) - _NEGATION_CUES - _NEGATION_FILLERS - words
        and follow - _NEGATION_FILLERS - _PRONOUNS
        and follow - _NEGATION_FILLERS - _PRONOUNS <= words
        and not _negation(next_part)[0]
        and _numbers(next_part) <= _numbers(sentence)
    )


def _part_contradiction(
    part: str, evidence_sentences: list[str], all_sentences: list[str] = (), next_part: str = ""
) -> str:
    content = _content_tokens(part)
    # Too short to judge, e.g. a markdown fragment such as "`code_agent/`".
    if not content or len(_tokens(part)) < 3:
        return ""
    sentence, overlap = _best_match(content, evidence_sentences)
    # Only evidence about the same subject can contradict this part of the claim.
    if overlap < 0.5:
        return ""
    if _denies_another_value(part, sentence, next_part):
        return ""
    # Numbers are read across the whole sentence ("In 2024, revenue rose by 5%").
    part_numbers, sentence_numbers = _numbers(part), _numbers(sentence)
    if part_numbers and sentence_numbers and not part_numbers <= sentence_numbers:
        # Figures computed from the evidence about this subject are not contradictions.
        subject = [sentence] + [
            other for other in all_sentences if len(content & _content_tokens(other)) / len(content) >= 0.5
        ]
        operands = {number for item in subject for number in _numbers(item)}
        percents = {number for item in subject for number in _percent_numbers(item)}
        derived = _derived_numbers(part_numbers, operands, percents, part)
        rest = part_numbers - derived
        # A computed comparison takes its other figures ("2024", "2025") from the sentences it compares.
        if derived and rest <= operands:
            rest = set()
        # A report states the year once, not in every sentence: "the surplus was 610,000 in 2025" fits
        # a sentence without a year when the same page names 2025.
        if not any(_YEAR_RE.match(number) for number in sentence_numbers):
            page_numbers = {number for item in evidence_sentences for number in _numbers(item)}
            rest = {number for number in rest if not (_YEAR_RE.match(number) and number in page_numbers)}
        # A claim can join two evidence sentences ("opens in 2026 and hires 350 engineers"),
        # so each side of an "and" may take its numbers from the sentence that side matches.
        # Retrieved text often holds other figures about the same subject ("grew to 23 MW in 2025"
        # beside "targets 30 MW by 2026"); a different figure contradicts only when no retrieved
        # sentence about the subject states the claim's own numbers.
        if (
            rest
            and not rest <= sentence_numbers
            and not all(_side_numbers_match(side, evidence_sentences, derived) for side in _AND_RE.split(part))
            and not _numbers_stated(part, all_sentences, derived)
        ):
            return "numeric"
    agrees = opposite = False
    part_words, sentence_words = set(_tokens(part)), set(_tokens(sentence))
    for left, right in _OPPOSITE_FAMILIES:
        # Only one-sided statements can be opposites ("failed before, passed after" is not one).
        mine, other = _sides(part, left, right), _sides(sentence, left, right)
        if len(mine) == len(other) == 1:
            opposite = opposite or mine != other
            # "No net loss" and "net surplus" agree, so the "no" in one of them is accounted for.
            agrees = agrees or (mine == other and not part_words & sentence_words & (left | right))
    # A negation contradicts only when the other side is not negated and contains the
    # word it governs: "not available" against "available", but "runs tests, not
    # shell commands" still supports "runs tests".
    part_negated, part_governed = _negation(part)
    sentence_negated, sentence_governed = _negation(sentence)
    if part_negated != sentence_negated and not agrees:
        governed, plain = (part_governed, sentence) if part_negated else (sentence_governed, part)
        if {_stem(word) for word in governed} & {_stem(word) for word in _TOKEN_RE.findall(plain.casefold())}:
            return "negation"
    return "opposite" if opposite else ""


# "Revenue was 4.82 million, up 11 percent" says it rose; "up to 10 MB" and "set up" do not.
_UP_RE = re.compile(r"\bup (?=(?:by |from )?\d)", re.I)
_DOWN_RE = re.compile(r"\bdown (?=(?:by |from )?\d)", re.I)
# "On" and "off" mean enabled and disabled only in phrases like these; alone they are too common.
_ON_RE = re.compile(r"\b(?:(?:turned|switched|toggled)\s+on|on\s+by\s+default)\b", re.I)
_OFF_RE = re.compile(r"\b(?:(?:turned|switched|toggled)\s+off|off\s+by\s+default)\b", re.I)


_CONDITION_WORDS = {"when", "if", "unless", "once", "whether"}
_IDENTIFIER_RE = re.compile(r"`[^`\s]*[_./][^`\s]*`")


def _sides(text: str, left: set[str], right: set[str]) -> set[str]:
    """Which sides of an opposite pair a text states; a negated word states the other side.

    "Revenue did not fall" agrees with "revenue rose" and "revenue did not rise" contradicts it.
    """
    # A name such as `GRAPH_WEB_HITL_ENABLED` or `docs/disabled.md` states nothing; a value such as `true` does.
    text = _IDENTIFIER_RE.sub(" ", text)
    text = _OFF_RE.sub("disabled by default", _ON_RE.sub("enabled by default", text))
    words = _negation_words(_DOWN_RE.sub("fell ", _UP_RE.sub("rose ", text)))
    sides = set()
    for index, word in enumerate(words):
        if word not in left and word not in right:
            continue
        # "Memory, when it is enabled, ..." does not say that memory is enabled.
        if _CONDITION_WORDS & set(words[max(0, index - 4):index]):
            continue
        # The negation may be a few words back ("no net loss", "did not really fall"), but not across an "and".
        before = words[max(0, index - 3):index]
        for joiner in ("and", "or", "only"):
            if joiner in before:
                before = before[len(before) - before[::-1].index(joiner):]
        sides.add("left" if (word in left) != bool(_NEGATION_CUES & set(before)) else "right")
    return sides


# "The pilot was delayed because the supplier went bankrupt" shares most of its words with "the
# pilot was delayed because permits were not issued", so word overlap scores it as supported. A
# stated reason is the claim's point: it must itself appear in the evidence.
_REASON_RE = re.compile(
    r"\b(?:because(?:\s+of)?|due\s+to|owing\s+to|as\s+a\s+result\s+of|caused\s+by|thanks\s+to|driven\s+by"
    r"|attributed\s+to|resulted\s+from|(?:is|are|was|were)\s+(?:mainly\s+|largely\s+|partly\s+)?linked\s+to)\s+",
    re.I,
)


def _reason_supported(claim: str, evidence_text: str) -> bool:
    """Whether at least half the content words of the claim's stated reason appear in the evidence."""
    parts = _REASON_RE.split(_CITATION_MARKER_RE.sub(" ", _MARKDOWN_LINK_RE.sub(" ", claim)), maxsplit=1)
    reason = {_stem(word) for word in _content_tokens(parts[1])} if len(parts) == 2 else set()
    if not reason:
        return True
    evidence = {_stem(word) for word in _content_tokens(evidence_text)}
    return len(reason & evidence) / len(reason) >= 0.5


# "The monthly hosting cost is about 2 cents" matched "a full run cost about 2 cents": the figure
# and most words agree, but one is a rate and the other a one-off amount. A figure stated per
# period needs an evidence sentence that gives it for the same period.
_PERIODS = {
    "second": "second", "minute": "minute", "hour": "hour", "hourly": "hour", "hr": "hour",
    "day": "day", "daily": "day", "week": "week", "weekly": "week", "month": "month",
    "monthly": "month", "mo": "month", "quarter": "quarter", "quarterly": "quarter",
    "year": "year", "yearly": "year", "annually": "year", "yr": "year",
}
_PERIOD_NOUNS = "second|minute|hour|day|week|month|quarter|year"
# "1,000 searches a month", "$5 per day", "10/hour"; "monthly cost" but not "monthly report".
_RATE_RE = re.compile(
    rf"\d[\d,.]*\s*(?:[^\W\d]+\s+){{0,3}}?(?:per|a|an|each|every)\s+({_PERIOD_NOUNS})\b"
    rf"|\d[\d,.]*\s*(?:[^\W\d]+\s*)?/\s*(hr|hour|day|week|mo|month|yr|year)\b"
    r"|\b(hourly|daily|weekly|monthly|quarterly|yearly|annually)\b"
    r"(?!\s+(?:reports?|meetings?|reviews?|updates?|summar(?:y|ies)|newsletters?|stand-?ups?|digests?|briefings?|calls?))",
    re.I,
)
# Any mention of a period in evidence counts, in any form.
_ANY_PERIOD_RE = re.compile(rf"\b({_PERIOD_NOUNS}|{'|'.join(_PERIODS)})s?\b", re.I)


def _negated_before(part: str, position: int) -> bool:
    before = re.sub(r"n't\b", " not", part[:position].casefold().replace(chr(0x2019), "'"))
    return bool((_NEGATION_CUES - {"without"} | {"nothing", "nobody"}) & set(_TOKEN_RE.findall(before)))


def _claim_periods(claim: str) -> set[str]:
    """The periods the claim states a figure for; "not open 24 hours a day" states none."""
    return {
        _PERIODS[next(group for group in match.groups() if group).casefold()]
        for part in _clauses(claim)
        for match in _RATE_RE.finditer(part)
        if not _negated_before(part, match.start())
    }


def _rate_supported(claim: str, evidence_sentences: list[str]) -> bool:
    """Whether every period the claim gives a figure for is given with that figure in the evidence."""
    claim = _CITATION_MARKER_RE.sub(" ", _MARKDOWN_LINK_RE.sub(" ", claim))
    periods = _claim_periods(claim)
    figures = {item for item in _numbers(claim) if not _YEAR_RE.match(item)}
    if not periods or not figures:
        return True
    for period in periods:
        if not any(
            figures & _numbers(sentence)
            and period in {_PERIODS.get(word.casefold().rstrip("s"), word.casefold().rstrip("s")) for word in _ANY_PERIOD_RE.findall(sentence)}
            for sentence in evidence_sentences
        ):
            return False
    return True


# "The project runs web searches without asking the user" shares "web searches" with any passage
# about search. Doing something with no one's say-so is the claim's point, so the evidence must
# say it too. A negated claim ("it never searches without asking") is not this assertion.
_WITHOUT_ASKING_RE = re.compile(
    r"\bwithout\s+(?:(?:first|ever|even|any)\s+)?"
    r"(?:asking|prompting|confirming|confirmation|approval|permission|consent|checking\s+with"
    r"|(?:the\s+)?(?:user|human|person)(?:'s)?\s+(?:approval|permission|consent|confirmation|input|review)"
    r"|(?:your|their|his|her)\s+(?:approval|permission|consent|confirmation|ok|okay))\b",
    re.I,
)


# Evidence that someone must agree first states the opposite: "require approval from the team lead",
# "with written permission", "asks first before running a web search".
_APPROVAL_NEEDED_RE = re.compile(
    r"\b(?:requires?|required|needs?|needed|must\s+(?:have|get|obtain|be\s+given)|only\s+with|with)\s+"
    r"(?:(?:the|a|an|your|their|his|her|written|prior|explicit|express|signed|user'?s?|team\s+lead'?s?|manager'?s?)\s+){0,2}"
    r"(?:approval|permission|consent|confirmation)\b"
    r"|\b(?:approval|permission|consent|confirmation)\s+(?:is\s+|are\s+)?(?:required|needed|necessary)\b"
    r"|\bask(?:s|ing)?\s+(?:you\s+|the\s+user\s+)?(?:first|before|for\s+(?:approval|permission|consent|confirmation))\b"
    r"|\bwaits?\s+for\s+(?:your\s+|the\s+user'?s?\s+|their\s+)?(?:approval|permission|consent|confirmation|ok|okay)\b",
    re.I,
)


def _approval_needed_sentence(claim: str, evidence_sentences: list[str]) -> str:
    """An evidence sentence about the claim's subject that says approval is needed, if one does."""
    content = {_stem(word) for word in _content_tokens(_WITHOUT_ASKING_RE.sub(" ", claim))}
    for sentence in evidence_sentences:
        if _APPROVAL_NEEDED_RE.search(sentence) and not _WITHOUT_ASKING_RE.search(sentence):
            shared = content & {_stem(word) for word in _content_tokens(sentence)}
            if content and len(shared) / len(content) >= 0.3:
                return sentence
    return ""


def _asserts_without_asking(claim: str) -> bool:
    for part in _clauses(claim):
        match = _WITHOUT_ASKING_RE.search(part)
        if match and not _negated_before(part, match.start()):
            return True
    return False


def _sentences(text: str) -> list[str]:
    return [item for item in _SENTENCE_RE.split(_CITATION_MARKER_RE.sub(" ", text)) if item.strip()]


def _contradiction(claim: str, evidence_text: str, all_sentences: list[str] = ()) -> str:
    """Name how evidence about the same subject states the opposite of the claim, if it does.

    Word overlap alone scores "X is not available" as strong support for
    "X is available"; this checks numbers, negation and opposite words for each
    clause of the claim.
    """
    evidence_sentences = _sentences(evidence_text)
    parts = _clauses(_CITATION_MARKER_RE.sub(" ", _MARKDOWN_LINK_RE.sub(" ", claim)))
    for part, next_part in zip(parts, [*parts[1:], ""]):
        found = _part_contradiction(part, evidence_sentences, all_sentences, next_part)
        if found:
            return found
    return ""


class GroundingPolicy(BaseModel):
    version: str = "grounding-policy-v3"
    required_routes: set[str] = Field(
        default_factory=lambda: {"web", "hybrid", "rag", "kg", "math"}
    )
    min_claim_score: float = Field(default=0.22, ge=0, le=1)
    min_high_risk_claim_score: float = Field(default=0.35, ge=0, le=1)
    min_coverage: float = Field(default=0.8, ge=0, le=1)
    fail_closed: bool = True


class EvidenceItem(BaseModel):
    evidence_id: str
    source_type: Literal["web", "rag", "knowledge_graph", "math"]
    text: str
    urls: list[str] = Field(default_factory=list)
    fingerprint: str


class ClaimAssessment(BaseModel):
    claim_index: int
    claim: str
    claim_fingerprint: str
    best_evidence_id: str = ""
    support_score: float = 0
    supported: bool = False
    high_risk: bool = False
    contradiction: Literal["", "numeric", "negation", "opposite", "meaning"] = ""
    # The evidence that states the opposite, so a reader can see why the claim was blocked.
    contradiction_evidence_id: str = ""
    # The claim gives a reason ("because ...") that no qualifying evidence states.
    unsupported_reason: bool = False
    # The detail the evidence lacks although the rest matches: a reason, a figure's period
    # ("a month") or doing something without asking.
    unsupported_detail: Literal["", "reason", "rate", "without_asking"] = ""
    # "meaning" when the optional model overruled the rules.
    decided_by: Literal["rules", "meaning"] = "rules"
    citation_urls: list[str] = Field(default_factory=list)
    invalid_citation_urls: list[str] = Field(default_factory=list)


class GroundingReport(BaseModel):
    schema_version: str = "1.0"
    policy_version: str
    route: str
    verification_required: bool
    passed: bool
    action: GroundingAction
    confidence: float
    claim_coverage: float
    citation_precision: float
    total_claims: int
    supported_claims: int
    unsupported_high_risk_claims: int
    contradicted_claims: int = 0
    evidence_count: int
    evidence_fingerprints: list[str]
    claims: list[ClaimAssessment]
    reason: str
    report_fingerprint: str = ""


def _split_evidence(source_type: str, value: str) -> list[EvidenceItem]:
    text = (value or "").strip()
    if not text or "not required for" in text.casefold() or "retrieval failed:" in text.casefold():
        return []
    chunks = [item.strip() for item in re.split(r"\n\s*\n|(?=\n-\s)", text) if item.strip()]
    if not chunks:
        chunks = [text]
    result: list[EvidenceItem] = []
    normalized_type = "knowledge_graph" if source_type == "kg" else source_type
    for index, chunk in enumerate(chunks[:50]):
        bounded = chunk[:4000]
        fingerprint = _fingerprint({"source_type": normalized_type, "text": bounded})
        result.append(
            EvidenceItem(
                evidence_id=f"ev_{normalized_type}_{index}_{fingerprint[:10]}",
                source_type=normalized_type,
                text=bounded,
                urls=sorted(set(_URL_RE.findall(bounded))),
                fingerprint=fingerprint,
            )
        )
    return result


def evidence_from_state(state: Mapping[str, object]) -> list[EvidenceItem]:
    if state.get("evidence_quality_report"):
        raw = state.get("adjudicated_evidence") or []
        if isinstance(raw, list):
            return [EvidenceItem.model_validate(item) for item in raw]
    evidence: list[EvidenceItem] = []
    for source_type, field in (
        ("web", "web_notes"),
        ("rag", "rag_notes"),
        ("kg", "kg_notes"),
        ("math", "math_result"),
    ):
        evidence.extend(_split_evidence(source_type, str(state.get(field) or "")))
    return evidence


# "Therefore, I cannot provide the figure" is as much a non-claim as "I cannot provide the figure".
_CONNECTIVE_RE = re.compile(r"^(?:therefore|so|thus|hence|unfortunately|however|as a result|in short),?\s+", re.I)


def extract_claims(answer: str) -> list[str]:
    clean = re.sub(r"```.*?```", "", answer or "", flags=re.DOTALL)
    claims: list[str] = []
    pieces, rest = take_complete_sentences(clean)
    for fragment in [*pieces, rest]:
        claim = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", fragment).strip()
        if not claim or len(claim) < 12 or claim.endswith("?"):
            continue
        if _CONNECTIVE_RE.sub("", claim).casefold().startswith(_NON_CLAIM_PREFIXES):
            continue
        if not re.search(r"[A-Za-z]", claim):
            continue
        claims.append(claim[:1000])
    return claims[:50]


def _support_score(claim: str, evidence: EvidenceItem) -> float:
    claim_tokens = set(_tokens(_MARKDOWN_LINK_RE.sub("", claim)))
    evidence_tokens = set(_tokens(evidence.text))
    if not claim_tokens or not evidence_tokens:
        return 0
    lexical = len(claim_tokens & evidence_tokens) / len(claim_tokens)
    semantic = max(0.0, _cosine(_features(claim), _features(evidence.text)))
    return min(1.0, 0.7 * lexical + 0.3 * semantic)


_EVIDENCE_LABEL_RE = re.compile(
    r"^[-\s]*(?:source=[^,\s]+,?\s*)?(?:page=\d+,?\s*)?(?:\w+=[\d.]+[:,]?\s*)*(?:(?:Snippet|Date):\s*)?"
)
_SOURCE_RE = re.compile(r"\bsource=([^,\s]+)")
# "The documents do not give a reason" is about the evidence, so no sentence in it can contradict it.
_ABOUT_EVIDENCE_RE = re.compile(
    r"^\s*(?:i['\u2019]m sorry|sorry|unfortunately)\b"
    r"|(?:\b(?:not|no|never|cannot|without)\b|n['\u2019]t\b)[^.]*"
    r"\b(?:reasons?|information|details?|evidence|mention\w*|stated?|says?|specif\w+|provided?|given|indicat\w+)\b",
    re.I,
)


def _evidence_sentences(evidence: list[EvidenceItem]) -> list[EvidenceSentence]:
    """Each prose sentence of the evidence, alone and joined with the next, under its document's title."""
    found: dict[EvidenceSentence, None] = {}
    for item in evidence:
        # Graph edges and sums are not sentences.
        if item.source_type not in {"rag", "web"}:
            continue
        source = _SOURCE_RE.search(item.text)
        title = re.sub(r"[_\-/]+", " ", re.sub(r"\.\w+$", "", source.group(1).split("/")[-1])) if source else ""
        texts = [
            _EVIDENCE_LABEL_RE.sub("", sentence).strip()
            for sentence in _sentences(item.text) if not _URL_RE.search(sentence)
        ]
        texts = [text for text in texts if len(text) > 8]
        for text in [*texts, *(f"{first} {second}" for first, second in zip(texts, texts[1:]))]:
            found[EvidenceSentence(item.evidence_id, title, text)] = None
    return list(found)


def _second_opinion(claim: str, evidence: list[EvidenceItem], meaning: MeaningCheck) -> Opinion | None:
    words = _content_tokens(claim) | _numbers(claim)

    def closeness(item: EvidenceSentence) -> float:
        # Of two sentences that share the same words with the claim, the shorter one is closer.
        return len(words & (_content_tokens(item.text) | _numbers(item.text))) / (1 + 0.002 * len(item.text))

    sentences = sorted(_evidence_sentences(evidence), key=closeness, reverse=True)
    try:
        opinion = meaning(claim, sentences)
        # The model misreads table rows as denials, so a row may back a claim but never block one.
        if opinion and sentences[0].text.count("|") >= 2:
            opinion = replace(opinion, contradiction=0.0)
        return opinion
    except Exception as exc:
        logger.warning("meaning_check_failed error_type=%s", type(exc).__name__)
        return None


def _apply_second_opinion(
    assessment: ClaimAssessment, evidence: list[EvidenceItem], meaning: MeaningCheck
) -> ClaimAssessment:
    """Let the model overrule the rules where it is very sure and they are known to be weak.

    It may accept a claim the rules found too little shared wording for, or block one they accepted.
    It never overrules a contradiction the rules found or a citation that was not retrieved, and never
    vouches for a figure the evidence does not state: the rules are better with negation and numbers.
    """
    if assessment.contradiction or assessment.invalid_citation_urls:
        return assessment
    claim = _CITATION_MARKER_RE.sub(" ", _MARKDOWN_LINK_RE.sub(" ", assessment.claim))
    if assessment.supported:
        if _ABOUT_EVIDENCE_RE.search(claim):
            return assessment
    elif not _numbers(claim) <= {number for item in evidence for number in _numbers(item.text)}:
        return assessment
    opinion = _second_opinion(claim, evidence, meaning)
    if opinion is None:
        return assessment
    if assessment.supported and opinion.vetoes:
        return assessment.model_copy(update={
            "supported": False,
            "contradiction": "meaning",
            "contradiction_evidence_id": opinion.contradiction_evidence_id,
            "decided_by": "meaning",
        })
    if not assessment.supported and opinion.rescues:
        return assessment.model_copy(update={
            "supported": True,
            "unsupported_reason": False,
            "unsupported_detail": "",
            "best_evidence_id": opinion.entailment_evidence_id,
            "decided_by": "meaning",
        })
    return assessment


# "The assumption that revenue fell is incorrect" is true when the evidence contradicts "revenue fell".
_REJECTION_RE = re.compile(
    r"^(?:(?:however|in fact|actually|but),?\s+)?(?:the|your|this|that)\s+"
    r"(?:assumption|premise|claim|idea|statement|suggestion|notion|belief)\s+that\s+(?P<inner>.+?)\s+"
    r"(?:is|was|are|were)\s+(?:not\s+(?:correct|true|accurate|right)|incorrect|wrong|false|inaccurate|mistaken"
    r"|untrue)\b",
    re.I,
)


# A sentence in quotes is an example or someone's words, not what the source states: the docs quote
# "The pilot was delayed because the supplier went bankrupt" as a claim the checker must reject.
_QUOTE_MARK_RE = re.compile(r"[\"\u201c\u201d]")
# A claim about what someone said may rest on the quote.
_REPORTED_SPEECH_RE = re.compile(
    r"\b(?:said|says|say|told|wrote|writes|quoted|quotes|stated|states|according to|in (?:his|her|their) words)\b",
    re.I,
)


def _quoted_spans(text: str, start: int) -> list[tuple[int, int]]:
    """Spans of quoted sentences (four words or more) in `text`, scanning from `start`.

    A passage is a slice of a document, so it can begin or end inside a quote: a closing mark
    before any opening one closes a quote that began before the slice, and an opening mark that
    is never closed runs to the end.
    """
    spans: list[tuple[int, int]] = []
    opened: int | None = None
    first = True
    for mark in _QUOTE_MARK_RE.finditer(text, start):
        i, char = mark.start(), mark[0]
        before = text[i - 1] if i > start else " "
        after = text[i + 1] if i + 1 < len(text) else " "
        if char == "\u201c" or (char == '"' and (before.isspace() or before in "([{:") and not after.isspace()):
            opened = i
        elif opened is not None:
            if len(text[opened + 1 : i].split()) >= 4:
                spans.append((opened, i + 1))
            opened = None
        elif first and not before.isdigit():
            # The slice began inside a quote; only when the text before reads as part of one sentence.
            head = text[start:i]
            if len(head) <= 300 and not re.search(r"[.!?]\s", head):
                spans.append((start, i + 1))
        first = False
    if opened is not None and len(text[opened + 1 :].split()) >= 4:
        spans.append((opened, len(text)))
    return spans


def _without_quotes(item: EvidenceItem) -> EvidenceItem:
    label = _EVIDENCE_LABEL_RE.match(item.text)
    spans = _quoted_spans(item.text, label.end() if label else 0)
    if not spans:
        return item
    text, last = [], 0
    for begin, end in spans:
        text.append(item.text[last:begin])
        last = end
    text.append(item.text[last:])
    return item.model_copy(update={"text": " ".join(text)})


def _assess_rejection(
    index: int, claim: str, evidence: list[EvidenceItem], allowed_urls: set[str], policy: GroundingPolicy,
    integrity_key: bytes | None, meaning: MeaningCheck | None,
) -> ClaimAssessment | None:
    """Judge a claim that rejects an assumption by what the evidence says about the assumption."""
    match = _REJECTION_RE.match(re.sub(r"\*\*|`", "", _CITATION_MARKER_RE.sub(" ", claim)).strip())
    if not match:
        return None
    inner = _assess_claim(index, match.group("inner"), evidence, allowed_urls, policy, integrity_key, meaning)
    if inner.contradiction:
        update = {"supported": not _MARKDOWN_LINK_RE.findall(claim) or not inner.invalid_citation_urls,
                  "contradiction": "", "best_evidence_id": inner.contradiction_evidence_id,
                  "contradiction_evidence_id": "", "unsupported_reason": False, "unsupported_detail": ""}
    elif inner.supported:
        # The evidence states what the claim calls wrong.
        update = {"supported": False, "contradiction": "negation", "contradiction_evidence_id": inner.best_evidence_id}
    else:
        return None
    return inner.model_copy(update={**update, "claim": claim, "claim_fingerprint": _fingerprint(claim, integrity_key)})


def _assess_claim(
    index: int,
    claim: str,
    evidence: list[EvidenceItem],
    allowed_urls: set[str],
    policy: GroundingPolicy,
    integrity_key: bytes | None = None,
    meaning: MeaningCheck | None = None,
) -> ClaimAssessment:
    rejection = _assess_rejection(index, claim, evidence, allowed_urls, policy, integrity_key, meaning)
    if rejection is not None:
        return rejection
    # "The documents do not say X" stays judged as before; only claims about the world lose the quotes.
    if not _REPORTED_SPEECH_RE.search(claim) and not _ABOUT_EVIDENCE_RE.search(claim):
        evidence = [_without_quotes(item) for item in evidence]
    scored = sorted(
        ((item, _support_score(claim, item)) for item in evidence),
        key=lambda pair: (-pair[1], pair[0].evidence_id),
    )
    best_item, best_score = scored[0] if scored else (None, 0.0)
    claim_urls = _MARKDOWN_LINK_RE.findall(claim)
    claim_invalid = sorted(set(claim_urls) - allowed_urls)
    high_risk = bool(_HIGH_RISK_RE.search(_MARKDOWN_LINK_RE.sub("", claim)))
    threshold = policy.min_high_risk_claim_score if high_risk else policy.min_claim_score
    # Any qualifying evidence that states the opposite blocks the claim, even
    # if another item appears to support it.
    all_sentences = [sentence for item in evidence for sentence in _sentences(item.text)]
    contradiction, contradiction_evidence_id = next(
        (
            (found, item.evidence_id)
            for item, score in scored
            if score >= threshold
            for found in [_contradiction(claim, item.text, all_sentences)]
            if found
        ),
        ("", ""),
    )
    # "Can search the web without approval" against "web searches require approval".
    if not contradiction and _asserts_without_asking(claim):
        contradiction, contradiction_evidence_id = next(
            (
                ("opposite", item.evidence_id)
                for item, score in scored
                if score >= threshold and _approval_needed_sentence(claim, _sentences(item.text))
            ),
            ("", ""),
        )
    qualifying = [item for item, score in scored if score >= threshold]
    unsupported_reason = not any(_reason_supported(claim, item.text) for item in qualifying)
    qualifying_sentences = [sentence for item in qualifying for sentence in _sentences(item.text)]
    unsupported_detail = (
        "" if contradiction
        else "reason" if unsupported_reason
        else "rate" if not _rate_supported(claim, qualifying_sentences)
        else "without_asking" if _asserts_without_asking(claim) and not any(_WITHOUT_ASKING_RE.search(s) for s in qualifying_sentences)
        else ""
    )
    supported = best_score >= threshold and not claim_invalid and not contradiction and not unsupported_detail
    assessment = ClaimAssessment(
        claim_index=index,
        claim=claim,
        claim_fingerprint=_fingerprint(claim, integrity_key),
        best_evidence_id=best_item.evidence_id if best_item else "",
        support_score=round(best_score, 6),
        supported=supported,
        high_risk=high_risk,
        contradiction=contradiction,
        contradiction_evidence_id=contradiction_evidence_id,
        unsupported_reason=unsupported_reason and best_score >= threshold,
        unsupported_detail=unsupported_detail if best_score >= threshold else "",
        citation_urls=claim_urls,
        invalid_citation_urls=claim_invalid,
    )
    return _apply_second_opinion(assessment, evidence, meaning) if meaning else assessment


def take_complete_sentences(buffer: str) -> tuple[list[str], str]:
    """Split finished sentences off the front of a streaming buffer.

    Sentences end where extract_claims splits, so a fragment checked while streaming holds the
    same claims the full-answer verifier sees. Each piece keeps its trailing whitespace, and a
    fenced code block stays whole until it closes.
    """
    pieces: list[str] = []
    start = 0
    for match in _SENTENCE_RE.finditer(buffer):
        # Separator at the very end may still grow, or the next token may be a new list item.
        if match.end() == len(buffer):
            break
        piece = buffer[start:match.end()]
        # A line break always ends a piece; a space after "2." or "e.g." does not.
        if piece.count("```") % 2 or ("\n" not in match.group() and _JOINS_NEXT_RE.search(piece)):
            continue
        pieces.append(piece)
        start = match.end()
    return pieces, buffer[start:]


def fragment_is_supported(
    fragment: str,
    evidence: list[EvidenceItem],
    policy: GroundingPolicy | None = None,
    meaning: MeaningCheck | None = None,
) -> bool:
    """Whether part of a draft may be shown before the full answer is verified.

    Stricter than the release policy: every claim in the fragment must be supported, free of
    contradiction and cite only retrieved URLs. Text with no factual claim passes.
    """
    policy = policy or GroundingPolicy()
    allowed_urls = {url for item in evidence for url in item.urls}
    return all(
        _assess_claim(index, claim, evidence, allowed_urls, policy, meaning=meaning).supported
        for index, claim in enumerate(extract_claims(fragment))
    )


def verify_grounding(
    *,
    route: str,
    answer: str,
    evidence: list[EvidenceItem],
    policy: GroundingPolicy | None = None,
    integrity_key: bytes | None = None,
    meaning: MeaningCheck | None = None,
) -> GroundingReport:
    """Check every claim of an answer. `meaning` adds the optional model's second opinion."""
    policy = policy or GroundingPolicy()
    normalized_route = (route or "general").casefold()
    required = normalized_route in policy.required_routes
    claims = extract_claims(answer)
    if not required:
        report = GroundingReport(
            policy_version=policy.version,
            route=normalized_route,
            verification_required=False,
            passed=True,
            action="not_required",
            confidence=1.0,
            claim_coverage=1.0,
            citation_precision=1.0,
            total_claims=len(claims),
            supported_claims=len(claims),
            unsupported_high_risk_claims=0,
            evidence_count=len(evidence),
            evidence_fingerprints=[item.fingerprint for item in evidence],
            claims=[],
            reason="route_not_evidence_bound",
        )
        report.report_fingerprint = _fingerprint(
            report.model_dump(mode="json", exclude={"report_fingerprint"}), integrity_key
        )
        return report

    allowed_urls = {url for item in evidence for url in item.urls}
    cited_urls = _MARKDOWN_LINK_RE.findall(answer or "")
    invalid_urls = sorted(set(cited_urls) - allowed_urls)
    citation_precision = (
        sum(url in allowed_urls for url in cited_urls) / len(cited_urls) if cited_urls else 1.0
    )
    assessments = [
        _assess_claim(index, claim, evidence, allowed_urls, policy, integrity_key, meaning)
        for index, claim in enumerate(claims)
    ]

    total_weight = sum(2 if item.high_risk else 1 for item in assessments)
    supported_weight = sum(
        (2 if item.high_risk else 1) for item in assessments if item.supported
    )
    coverage = supported_weight / total_weight if total_weight else 1.0
    supported_count = sum(item.supported for item in assessments)
    unsupported_high_risk = sum(item.high_risk and not item.supported for item in assessments)
    contradicted = sum(bool(item.contradiction) for item in assessments)
    # A claim that states the opposite of the evidence is never averaged away by coverage.
    passed = coverage >= policy.min_coverage and not invalid_urls and not contradicted
    if passed:
        action: GroundingAction = "pass"
        reason = "claim_coverage_and_citations_passed"
    elif policy.fail_closed and (not evidence or coverage < 0.5):
        action = "abstain"
        reason = "insufficient_support_for_majority_claims"
    else:
        # Repair keeps only supported claims, so an unsupported high-risk or contradicted
        # claim is never released; the verified rest of the answer still is.
        action = "repair"
        reason = (
            "remove_contradicted_claims" if contradicted
            else "remove_unsupported_high_risk_claims" if unsupported_high_risk
            else "remove_unsupported_claims_or_invalid_citations"
        )
    confidence = max(0.0, min(1.0, coverage * citation_precision))
    report = GroundingReport(
        policy_version=policy.version + ("+meaning" if meaning else ""),
        route=normalized_route,
        verification_required=True,
        passed=passed,
        action=action,
        confidence=round(confidence, 6),
        claim_coverage=round(coverage, 6),
        citation_precision=round(citation_precision, 6),
        total_claims=len(assessments),
        supported_claims=supported_count,
        unsupported_high_risk_claims=unsupported_high_risk,
        contradicted_claims=contradicted,
        evidence_count=len(evidence),
        evidence_fingerprints=[item.fingerprint for item in evidence],
        claims=assessments,
        reason=reason,
    )
    report.report_fingerprint = _fingerprint(
        report.model_dump(mode="json", exclude={"report_fingerprint"}), integrity_key
    )
    return report


def verify_report(report: GroundingReport, integrity_key: bytes | None = None) -> bool:
    expected = _fingerprint(
        report.model_dump(mode="json", exclude={"report_fingerprint"}), integrity_key
    )
    return hmac.compare_digest(report.report_fingerprint, expected)


def _keep_supported_fragments(answer: str, supported: set[str]) -> str:
    # Same fragments the stream released, so the repaired answer keeps the draft's layout.
    pieces, rest = take_complete_sentences(answer)
    kept = [
        piece for piece in [*pieces, rest]
        if all(claim in supported for claim in extract_claims(piece))
        # A citation left without its sentence is not an answer.
        and (_CITATION_MARKER_RE.sub("", piece).strip() or not piece.strip())
    ]
    return "".join(kept).strip()


def repair_answer(
    report: GroundingReport, evidence: list[EvidenceItem], answer: str = ""
) -> str:
    if report.action == "abstain":
        return (
            "I don’t have enough verified evidence to answer this reliably. "
            "I’d rather leave the claim unresolved than present unsupported information."
        )
    supported = [item.claim for item in report.claims if item.supported]
    if not supported:
        return (
            "I don’t have enough verified evidence to answer this reliably. "
            "Please provide another source or broaden the retrieval scope."
        )
    repaired = _keep_supported_fragments(answer, set(supported)) if answer else ""
    repaired = repaired or " ".join(supported)
    allowed_urls = sorted({url for item in evidence for url in item.urls})
    cited = [url for url in _MARKDOWN_LINK_RE.findall(repaired) if url in allowed_urls]
    if report.route in {"web", "hybrid"} and allowed_urls and not cited:
        repaired += "\n\nVerified sources: " + ", ".join(
            f"[source {index}]({url})" for index, url in enumerate(allowed_urls[:3], start=1)
        )
    return repaired + "\n\nI omitted claims that could not be verified against the retrieved evidence."
