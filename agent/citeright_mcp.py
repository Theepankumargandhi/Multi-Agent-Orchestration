"""CiteRight as an MCP server: search your documents, and fact-check any answer against them.

Any MCP client (Claude Code, Claude Desktop, Cursor, ...) can call it over stdio:

    python run_mcp.py

Tools:
- search_documents: passages from the shared docs and your uploads, each with its file and page.
- check_answer: each claim in an answer, from any model or person, marked supported, unsupported
  or contradicted, with the passage that decides it, plus the answer with unverified claims removed.
- add_document / list_documents: index a local PDF, Markdown or text file for the tools above.

Everything runs locally: retrieval uses the configured embeddings (`RAG_EMBEDDING_BACKEND=local`
needs no API key) and the checker is deterministic, so no model is called.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from agent.grounding import evidence_from_state, extract_claims, repair_answer, verify_grounding
from agent.meaning import configured_meaning_check

MAX_CLAIMS = 12
_PASSAGE_RE = re.compile(r"^-\s*source=(?P<source>[^,]+),\s*page=(?P<page>\d+)[^:]*:\s*(?P<text>.*)$", re.S)
_VERDICTS = {"pass": "supported", "repair": "partly_supported", "abstain": "not_supported"}

server = FastMCP(
    name="citeright",
    instructions=(
        "CiteRight searches the user's own documents and checks answers against them. "
        "Call search_documents before answering a question about the user's documents, and cite "
        "passages as [file, page N]. Call check_answer on a draft answer to see which claims the "
        "documents support, which they contradict, and which they do not mention."
    ),
)


def _rag():
    # Imported on first use, so importing this module for tests opens no store.
    from agent import local_rag

    return local_rag


def _owner() -> str:
    """Whose uploads the tools read and write: CITERIGHT_MCP_OWNER, else the app's local user."""
    return os.getenv("CITERIGHT_MCP_OWNER", "").strip() or _rag().LOCAL_UPLOAD_OWNER


def _passages(query: str, limit: int) -> list[str]:
    notes = _rag().search_local_knowledge(query, limit=limit, owner=_owner())
    notes = notes[0] if isinstance(notes, tuple) else notes
    return [line for line in str(notes or "").splitlines() if line.startswith("- ")]


def _passage(text: str) -> dict[str, Any]:
    match = _PASSAGE_RE.match(text.strip())
    if not match:
        return {"source": "", "page": None, "text": text.strip()[:400]}
    return {"source": match["source"].strip(), "page": int(match["page"]), "text": match["text"].strip()[:400]}


def _verified_answer(report, evidence, answer: str) -> str:
    """The answer's supported sentences, even when they are too few for the app to release.

    The app abstains below half support; a caller checking a draft still wants what holds up.
    """
    if report.action == "pass":
        return answer
    if not report.supported_claims:
        return ""
    return repair_answer(report.model_copy(update={"action": "repair"}), evidence, answer)


@server.tool(name="search_documents")
def search_documents(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Find passages about `query` in the user's documents (shared docs and uploads).

    Returns up to `limit` passages (at most 10), each with its source file, page and text.
    """
    if not query.strip():
        return []
    return [_passage(line) for line in _passages(query, max(1, min(int(limit), 10)))]


@server.tool(name="check_answer")
def check_answer(answer: str, question: str = "") -> dict[str, Any]:
    """Check each claim in `answer` against the user's documents.

    Evidence is retrieved for the question (if given) and for each claim. Every claim comes back
    as "supported", "unsupported" (the documents do not say it, or not for the reason it gives:
    `unsupported_reason`) or "contradicted" (they say
    otherwise: a different number, a negation, an opposite word, or, with the optional meaning
    check on, a conflicting meaning), with the deciding passage.
    `verified_answer` keeps only the supported sentences ("" when none is supported).
    """
    claims = extract_claims(answer)[:MAX_CLAIMS]
    if not claims:
        return {"verdict": "no_claims", "total_claims": 0, "claims": [], "verified_answer": answer}

    lines: list[str] = []
    for query in ([question] if question.strip() else []) + claims:
        for line in _passages(query, 3):
            if line not in lines:
                lines.append(line)
    evidence = evidence_from_state({"rag_notes": "\n".join(lines)})
    report = verify_grounding(
        route="rag", answer=answer, evidence=evidence, meaning=configured_meaning_check()
    )
    by_id = {item.evidence_id: item for item in evidence}

    results = []
    for claim in report.claims:
        if claim.contradiction:
            status, decided_by = "contradicted", by_id.get(claim.contradiction_evidence_id)
        else:
            status = "supported" if claim.supported else "unsupported"
            # For a reason the documents do not give, show what they say about the subject instead.
            shown = claim.supported or claim.unsupported_reason
            decided_by = by_id.get(claim.best_evidence_id) if shown else None
        results.append(
            {
                "claim": claim.claim,
                "status": status,
                "contradiction": claim.contradiction or None,
                "unsupported_reason": claim.unsupported_reason,
                "support_score": claim.support_score,
                "evidence": _passage(decided_by.text) if decided_by else None,
            }
        )
    return {
        "verdict": _VERDICTS.get(report.action, report.action),
        "total_claims": report.total_claims,
        "supported_claims": report.supported_claims,
        "contradicted_claims": report.contradicted_claims,
        "claims": results,
        "verified_answer": _verified_answer(report, evidence, answer),
    }


@server.tool(name="add_document")
def add_document(path: str) -> dict[str, Any]:
    """Index a local PDF, Markdown or text file so search_documents and check_answer can use it.

    A file with the same name replaces the earlier version.
    """
    file = Path(path).expanduser()
    if not file.is_file():
        return {"error": f"No file at {file}."}
    limit = int(os.getenv("MAX_UPLOAD_BYTES", "10485760"))
    if file.stat().st_size > limit:
        return {"error": f"The file is larger than MAX_UPLOAD_BYTES ({limit} bytes)."}
    rag = _rag()
    try:
        return rag.ingest_upload(_owner(), file.name, file.read_bytes())
    except rag.UploadError as error:
        return {"error": str(error)}


@server.tool(name="list_documents")
def list_documents() -> list[dict[str, Any]]:
    """The files indexed with add_document (or uploaded in the app as the same user), newest first."""
    return _rag().list_uploads(_owner())


if __name__ == "__main__":
    server.run(transport="stdio")
