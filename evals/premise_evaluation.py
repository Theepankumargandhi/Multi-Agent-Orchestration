"""Live check of questions that assume something the documents contradict.

Asks the real agent 20 questions with a false assumption ("Why did revenue fall?" when it rose)
and 10 with a true one, over the project docs and two fictional uploads. Each false-premise
answer is one of:

- corrected: it states what the documents say instead;
- declined: it says the documents do not support the question;
- accepted: anything else, including agreeing with the assumption.

The true-premise questions guard against an agent that argues with everything. Questions about
the Halden handbook are held out: they were not looked at while the fix was tuned.

    python -m evals.premise_evaluation --output data/evaluations/answers/premises.json

Needs GROQ_API_KEY; about 35 model calls per run. To score saved answers again after the
expected facts or forbidden phrases change, without calling the model:

    python -m evals.premise_evaluation --rescore data/evaluations/answers/premises.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

from evals.answer_evaluation import (
    HANDBOOK_FIXTURE,
    REPORT_FIXTURE,
    ROOT,
    add_run_options,
    build_store,
    check_provider,
    configure_environment,
    judge_text,
    run,
)

DATASET = ROOT / "evals" / "datasets" / "premise_eval.jsonl"


def verdict(result: dict) -> str:
    """Name the outcome of one scored answer."""
    if result.get("error"):
        return "error"
    if result["category"] == "true_premise":
        return "answered" if result["passed"] else "not answered"
    if not result["passed"]:
        return "accepted"
    return "corrected" if result["facts_found"] else "declined"


def rescore(path: Path) -> dict:
    """Score saved answers with the current dataset; the model is not called."""
    cases = {case["id"]: case for case in map(json.loads, DATASET.read_text(encoding="utf-8").splitlines()) if case}
    saved = json.loads(path.read_text(encoding="utf-8"))
    for result in saved["results"]:
        case = cases[result["id"]]
        if result.get("error"):
            continue
        facts_ok, forbidden, abstained = judge_text(case, result)
        blocked_or_paused = result.get("blocked") or result.get("paused_for_web_approval")
        if case["expect"] == "answer":
            passed = facts_ok and not forbidden and not blocked_or_paused
        else:
            passed = (facts_ok or abstained) and not forbidden and not blocked_or_paused
        result.update(
            {**case, "passed": passed, "facts_found": facts_ok, "abstained": abstained}
        )
        result["verdict"] = verdict(result)
    saved["summary"] = summarize(saved["results"])
    return saved


def summarize(results: list[dict]) -> dict:
    summary: dict[str, dict[str, int]] = {}
    for result in results:
        counts = summary.setdefault(f"{result['category']} / {result['split']}", {})
        counts[verdict(result)] = counts.get(verdict(result), 0) + 1
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data/evaluations/answers/premises.json"))
    parser.add_argument("--split", choices=["tuning", "held_out"], help="Run only one split.")
    parser.add_argument("--model", help="Chat model id (default: the configured Groq chat model).")
    parser.add_argument("--delay", type=float, default=4.0, help="Seconds between questions.")
    add_run_options(parser)
    parser.add_argument("--rescore", type=Path, help="Score saved answers again instead of asking the model.")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.rescore:
        saved = rescore(args.rescore)
        args.rescore.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        print(json.dumps(saved["summary"], indent=2))
        return 0

    cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    cases = [case for case in cases if args.split in (None, case["split"])]
    with tempfile.TemporaryDirectory(prefix="citeright-premise-eval-", ignore_cleanup_errors=True) as store_dir:
        configure_environment(Path(store_dir), args.provider, args.checker)
        args.model = check_provider(args)
        build_store((REPORT_FIXTURE, HANDBOOK_FIXTURE))
        results, model = asyncio.run(run(cases, args.model, args.delay))
        from agent import local_rag

        local_rag._reset_chroma_store_cache()  # release the files before the folder is removed

    for result in results:
        result["verdict"] = verdict(result)
    summary = summarize(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"model": model, "provider": args.provider, "checker": args.checker, "summary": summary,
             "results": results},
            indent=2,
        ), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
