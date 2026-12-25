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
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from agent import answer_check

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
    return answer_check.search_passages(_owner())(query, limit)


@server.tool(name="search_documents")
def search_documents(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Find passages about `query` in the user's documents (shared docs and uploads).

    Returns up to `limit` passages (at most 10), each with its source file, page and text.
    """
    if not query.strip():
        return []
    return [answer_check.passage(line) for line in _passages(query, max(1, min(int(limit), 10)))]


@server.tool(name="check_answer")
def check_answer(answer: str, question: str = "") -> dict[str, Any]:
    """Check each claim in `answer` against the user's documents.

    Evidence is retrieved for the question (if given) and for each claim. Every claim comes back
    as "supported", "unsupported" (the documents do not say it, or not with the detail it gives:
    `unsupported_detail` is "reason", "rate" for a figure per period, or "without_asking") or
    "contradicted" (they say
    otherwise: a different number, a negation, an opposite word, or, with the optional meaning
    check on, a conflicting meaning), with the deciding passage.
    `verified_answer` keeps only the supported sentences ("" when none is supported). At most 12
    claims are checked; `skipped_claims` counts the rest.
    """
    return answer_check.check_answer(answer, question, _passages)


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
