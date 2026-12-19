"""Measure whether the project docs and a user's uploads crowd each other out of search.

Builds a temporary index with this repository's docs and two uploaded PDFs (both fictional),
then asks the search the agent uses for its usual number of passages:

- uploads: 20 questions about the uploads; a hit is the right page of the right file;
- project docs: the 28 questions in retrieval_repo_docs.jsonl, asked as a user with no uploads
  and again as a user who has them; a hit is the right file.

    python -m evals.upload_retrieval_evaluation

Runs on this machine with the local embedding model: no API key, no model calls.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import tempfile
from pathlib import Path

from evals.answer_evaluation import OWNER, ROOT, _pdf, build_store, configure_environment

UPLOADS = ROOT / "evals" / "datasets" / "retrieval_uploads.jsonl"
PROJECT_DOCS = ROOT / "evals" / "datasets" / "retrieval_repo_docs.jsonl"
HANDBOOK_FIXTURE = ROOT / "evals" / "fixtures" / "upload_retrieval" / "halden_it_handbook.json"
_PASSAGE_RE = re.compile(r"^- source=(?P<source>.+?), page=(?P<page>\d+)", re.M)


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def passages(query: str, owner: str | None, limit: int, limit_with_uploads: int) -> list[tuple[str, int]]:
    """The (source, page) pairs the agent would be shown, best first."""
    from agent import local_rag

    notes = local_rag.search_local_knowledge(query, limit=limit, owner=owner, limit_with_uploads=limit_with_uploads)
    return [(match["source"], int(match["page"])) for match in _PASSAGE_RE.finditer(str(notes))]


def evaluate(limit: int, limit_with_uploads: int) -> dict:
    """Score every question against the index that is already built."""
    uploads, docs = _load(UPLOADS), _load(PROJECT_DOCS)
    found = {case["id"]: passages(case["query"], OWNER, limit, limit_with_uploads) for case in uploads}
    without = {case["id"]: passages(case["query"], None, limit, limit_with_uploads) for case in docs}
    with_uploads = {case["id"]: passages(case["query"], OWNER, limit, limit_with_uploads) for case in docs}

    def summary(cases: list[dict], results: dict, hit) -> dict:
        misses = [case["id"] for case in cases if not hit(case, results[case["id"]])]
        return {"hits": len(cases) - len(misses), "questions": len(cases), "misses": misses}

    def right_page(case, got):
        return (case["source"], case["page"]) in got

    def right_file(case, got):
        return any(source in case["relevant_ids"] for source, _ in got)

    shown = [len(got) for got in [*found.values(), *with_uploads.values()]]
    return {
        "limit": limit,
        "limit_with_uploads": limit_with_uploads,
        "uploads": summary(uploads, found, right_page),
        "project_docs_without_uploads": summary(docs, without, right_file),
        "project_docs_with_uploads": summary(docs, with_uploads, right_file),
        "mean_passages_shown": round(sum(shown) / len(shown), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="Passages per search (default: as the agent).")
    parser.add_argument("--limit-with-uploads", type=int, help="The same when the user has uploads.")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="citeright-upload-eval-", ignore_cleanup_errors=True) as store_dir:
        configure_environment(Path(store_dir))
        build_store()  # the project docs and the Tidewater report
        from agent import local_rag

        handbook = json.loads(HANDBOOK_FIXTURE.read_text(encoding="utf-8"))
        local_rag.ingest_upload(OWNER, handbook["file_name"], _pdf(handbook["pages"]))
        agent = importlib.import_module("agent.research_assistant")
        result = evaluate(args.limit or agent.RAG_PASSAGES, args.limit_with_uploads or agent.RAG_PASSAGES_WITH_UPLOADS)
        print(json.dumps(result, indent=2))
        local_rag._reset_chroma_store_cache()  # release the files before the folder is removed
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
