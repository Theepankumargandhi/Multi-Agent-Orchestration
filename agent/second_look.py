"""A second look at sentences the grounding check could not verify.

The main graph calls this only when an answer about the user's documents has sentences the check
rejected. The first search used the question; a rejected sentence often fails because the page
that supports it never came back, not because it is false. So this agent searches again with each
rejected sentence as the query, asks the model to rewrite the answer from the larger set of
passages, and checks the rewrite. The main graph keeps the rewrite only when it verifies more
claims without adding contradictions; otherwise the original answer is repaired as before.

It is its own small graph (search, rewrite, recheck) and runs at most once per answer: the main
graph never sends a rewritten answer back here.
"""

from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, TypedDict

from langgraph.graph import END, StateGraph

from agent.grounding import GroundingReport

# Rejected sentences searched again, and passages kept per search. Bounded so a long, badly
# supported answer cannot turn into dozens of searches.
MAX_SENTENCES = 4
PASSAGES_PER_SENTENCE = 3

Search = Callable[[str], list[str]]
Rewrite = Callable[[str, str, list[str], str], Awaitable[str]]
Verify = Callable[[str, str], GroundingReport]


class SecondLookState(TypedDict, total=False):
    question: str
    draft: str
    rejected: list[str]
    notes: str
    original: dict
    new_passages: list[str]
    revised: str
    report: dict
    outcome: str


def rejected_sentences(report: dict) -> list[str]:
    return [str(claim.get("claim") or "") for claim in report.get("claims") or [] if not claim.get("supported")]


def is_better(new: GroundingReport, old: dict) -> bool:
    """More verified claims and no more contradictions, or an answer that now passes outright."""
    if new.contradicted_claims > int(old.get("contradicted_claims") or 0):
        return False
    return new.action == "pass" or new.supported_claims > int(old.get("supported_claims") or 0)


def build_second_look(search: Search, rewrite: Rewrite, verify: Verify):
    async def search_again(state: SecondLookState) -> dict:
        known = set((state.get("notes") or "").splitlines())
        found: list[str] = []
        for sentence in state.get("rejected", [])[:MAX_SENTENCES]:
            for line in (await asyncio.to_thread(search, sentence))[:PASSAGES_PER_SENTENCE]:
                if line not in known and line not in found:
                    found.append(line)
        return {"new_passages": found, "outcome": "" if found else "no_new_evidence"}

    async def rewrite_answer(state: SecondLookState) -> dict:
        notes = "\n".join([state.get("notes") or "", *state["new_passages"]]).strip()
        revised = await rewrite(state["draft"], state.get("question") or "", state.get("rejected", []), notes)
        return {"notes": notes, "revised": revised.strip()}

    async def recheck(state: SecondLookState) -> dict:
        if not state.get("revised"):
            return {"outcome": "no_rewrite"}
        report = await asyncio.to_thread(verify, state["revised"], state["notes"])
        better = is_better(report, state.get("original") or {})
        return {"report": report.model_dump(mode="json"), "outcome": "revised" if better else "not_better"}

    graph = StateGraph(SecondLookState)
    graph.add_node("search_again", search_again)
    graph.add_node("rewrite_answer", rewrite_answer)
    graph.add_node("recheck", recheck)
    graph.set_entry_point("search_again")
    graph.add_conditional_edges(
        "search_again",
        lambda state: END if state.get("outcome") == "no_new_evidence" else "rewrite_answer",
        {"rewrite_answer": "rewrite_answer", END: END},
    )
    graph.add_edge("rewrite_answer", "recheck")
    graph.add_edge("recheck", END)
    # No checkpoints of its own: it finishes inside one step of the main graph.
    return graph.compile(checkpointer=False)


REWRITE_INSTRUCTIONS = """
Some sentences in your draft answer could not be verified against the evidence. More passages
have now been found. Rewrite the answer using only the evidence below.

- Keep the sentences that are not listed as unverified, word for word, with their citations.
- For each unverified sentence: if the evidence supports it, keep it and cite the passage that
  supports it. If the evidence says something different, say what the evidence says instead. If
  the evidence does not cover it, leave it out.
- Do not add anything the draft did not try to say.
- Reply with the rewritten answer only.
""".strip()


def rewrite_prompt(draft: str, question: str, rejected: list[str], notes: str) -> str:
    listed = "\n".join(f"- {sentence}" for sentence in rejected)
    return (
        f"User question: {question}\n\n"
        "Local RAG evidence (end each sentence that uses it with a citation written exactly as "
        "【source=<source>, page=<page>】, copying source and page from its evidence line):\n"
        f"{notes}\n\nDraft answer:\n{draft}\n\nUnverified sentences:\n{listed}"
    )
