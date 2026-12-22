"""Compare the grounding rules with and without the optional meaning model, on labelled claims.

Each claim about a fictional document is labelled "supported" (true, usually in other words) or
"wrong" (often reusing the document's words). The tuning sets were used to choose the rules and the
model's cut-offs; the held-out sets were written after both were fixed.

    python scripts/download_meaning_model.py   # once, about 96 MB
    python -m evals.meaning_evaluation

No API key needed. The whole document is the evidence, so this measures the checker, not the search.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from agent.grounding import EvidenceItem, evidence_from_state, verify_grounding
from agent.meaning import MeaningCheck, load_meaning_model

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evals" / "datasets" / "meaning_claims.json"


def load_sets(path: Path = DATASET) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["sets"]


def evidence_for(item: dict) -> list[EvidenceItem]:
    """The document as the search returns it: one passage per page, with its source and page."""
    if "notes" in item:
        return evidence_from_state({"rag_notes": "\n".join(item["notes"])})
    if "fixture" in item:
        item = json.loads((ROOT / item["fixture"]).read_text(encoding="utf-8"))
    return evidence_from_state({"rag_notes": "\n".join(
        f"- source={item['file_name']}, page={number}, hybrid=0.0300: {' '.join(page)}"
        for number, page in enumerate(item["pages"], 1)
    )})


def check(claim: str, evidence: list[EvidenceItem], meaning: MeaningCheck | None = None) -> dict:
    report = verify_grounding(route="rag", answer=claim, evidence=evidence, meaning=meaning)
    return {
        "kept": bool(report.claims) and all(item.supported for item in report.claims),
        "decided_by": report.claims[0].decided_by if report.claims else "rules",
    }


def evaluate(sets: list[dict], meaning: MeaningCheck) -> tuple[list[dict], list[float]]:
    results, seconds = [], []
    for item in sets:
        evidence = evidence_for(item)
        for label in ("supported", "wrong"):
            for claim in item[label]:
                rules = check(claim, evidence)
                started = time.perf_counter()
                both = check(claim, evidence, meaning)
                seconds.append(time.perf_counter() - started)
                results.append({
                    "set": item["id"], "split": item["split"], "label": label, "claim": claim,
                    "rules_kept": rules["kept"], "kept": both["kept"], "decided_by": both["decided_by"],
                })
    return results, seconds


def summarize(results: list[dict]) -> dict:
    summary = {}
    for split in ("tuning", "held_out"):
        for label in ("supported", "wrong"):
            rows = [row for row in results if row["split"] == split and row["label"] == label]
            summary[f"{split}: {'correct claims kept' if label == 'supported' else 'wrong claims blocked'}"] = {
                "total": len(rows),
                "rules": sum(row["rules_kept"] == (label == "supported") for row in rows),
                "rules_and_model": sum(row["kept"] == (label == "supported") for row in rows),
            }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data/evaluations/grounding/meaning.json"))
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    meaning = load_meaning_model()
    if meaning is None:
        sys.exit("The model is not installed: run python scripts/download_meaning_model.py")
    results, seconds = evaluate(load_sets(), meaning)
    summary = summarize(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"median {statistics.median(seconds) * 1000:.0f} ms per claim, slowest {max(seconds) * 1000:.0f} ms")
    for row in results:
        if row["split"] == "held_out" and row["kept"] != (row["label"] == "supported"):
            print(f"still {'released' if row['kept'] else 'removed'} ({row['label']}, by {row['decided_by']}): {row['claim']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
