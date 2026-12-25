"""Check an answer someone else wrote against the user's documents, claim by claim.

Used by the web app's "Check an answer" page (POST /check) and the MCP server's check_answer tool.
No language model is called: passages are found with the configured embeddings and the checker
is ordinary code (plus the optional local meaning model), so a check costs nothing and gives the
same result every time.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from agent.grounding import _keep_supported_fragments, evidence_from_state, extract_claims, verify_grounding
from agent.meaning import configured_meaning_check

MAX_CLAIMS = 12
PASSAGES_PER_QUERY = 3
_PASSAGE_RE = re.compile(r"^-\s*source=(?P<source>[^,]+),\s*page=(?P<page>\d+)[^:]*:\s*(?P<text>.*)$", re.S)
# Pleasantries are not claims about the documents, so a pasted chatbot answer is not marked down for them.
_COURTESY_RE = re.compile(
    r"^(?:thanks?|thank you|great question|good question|hope (?:this|that) helps|i hope (?:this|that) helps"
    r"|let me know|feel free|happy to help|glad (?:to|i could) help|sure|certainly|of course)\b",
    re.I,
)
_VERDICTS = {"pass": "supported", "repair": "partly_supported", "abstain": "not_supported"}

Passages = Callable[[str, int], list[str]]


def search_passages(owner: str) -> Passages:
    """Passages from the shared docs and `owner`'s uploads, one evidence line each."""

    def passages(query: str, limit: int) -> list[str]:
        from agent import local_rag  # imported on first use, so importing this module opens no store

        notes = local_rag.search_local_knowledge(query, limit=limit, owner=owner)
        notes = notes[0] if isinstance(notes, tuple) else notes
        return [line for line in str(notes or "").splitlines() if line.startswith("- ")]

    return passages


def passage(text: str) -> dict[str, Any]:
    match = _PASSAGE_RE.match(text.strip())
    if not match:
        return {"source": "", "page": None, "text": text.strip()[:400]}
    return {"source": match["source"].strip(), "page": int(match["page"]), "text": match["text"].strip()[:400]}


def _verified_answer(report, answer: str) -> str:
    """The answer's supported sentences, in its own words and layout.

    Unlike the app, which abstains below half support and adds a note, this keeps whatever holds up.
    """
    if report.action == "pass":
        return answer
    supported = {claim.claim for claim in report.claims if claim.supported}
    return _keep_supported_fragments(answer, supported) if supported else ""


def check_answer(answer: str, question: str, passages: Passages) -> dict[str, Any]:
    """Mark each claim supported, unsupported or contradicted, with the passage that decides it."""
    checked = answer
    for claim in extract_claims(answer):
        if _COURTESY_RE.match(claim):
            checked = checked.replace(claim, "", 1)
    found = extract_claims(checked)
    claims = found[:MAX_CLAIMS]
    if not claims:
        return {
            "verdict": "no_claims", "total_claims": 0, "supported_claims": 0, "contradicted_claims": 0,
            "skipped_claims": 0, "claims": [], "verified_answer": answer,
        }
    # Only the claims that are checked are kept, so the verified answer never holds an unchecked one.
    if len(found) > MAX_CLAIMS:
        checked = " ".join(claims)

    lines: list[str] = []
    for query in ([question] if question.strip() else []) + claims:
        for line in passages(query, PASSAGES_PER_QUERY):
            if line not in lines:
                lines.append(line)
    evidence = evidence_from_state({"rag_notes": "\n".join(lines)})
    report = verify_grounding(route="rag", answer=checked, evidence=evidence, meaning=configured_meaning_check())
    by_id = {item.evidence_id: item for item in evidence}

    results = []
    for claim in report.claims:
        if claim.contradiction:
            status, decided_by = "contradicted", by_id.get(claim.contradiction_evidence_id)
        else:
            status = "supported" if claim.supported else "unsupported"
            # For a detail the documents do not give (a reason, a period, "without asking"),
            # show what they say about the subject instead.
            shown = claim.supported or bool(claim.unsupported_detail)
            decided_by = by_id.get(claim.best_evidence_id) if shown else None
        results.append(
            {
                "claim": claim.claim,
                "status": status,
                "contradiction": claim.contradiction or None,
                "unsupported_reason": claim.unsupported_reason,
                "unsupported_detail": claim.unsupported_detail or None,
                "support_score": claim.support_score,
                "evidence": passage(decided_by.text) if decided_by else None,
            }
        )
    return {
        "verdict": _VERDICTS.get(report.action, report.action),
        "total_claims": report.total_claims,
        "supported_claims": report.supported_claims,
        "contradicted_claims": report.contradicted_claims,
        "skipped_claims": len(found) - len(claims),
        "claims": results,
        "verified_answer": _verified_answer(report, checked),
    }
