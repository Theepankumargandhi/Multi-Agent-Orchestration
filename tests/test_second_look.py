"""The second-look subagent: searched again only when sentences fail, kept only when it checks out better."""

import importlib

import pytest

from agent.grounding import evidence_from_state, verify_grounding
from agent.second_look import build_second_look, is_better, rejected_sentences

research = importlib.import_module("agent.research_assistant")

FIRST = "- source=report.pdf, page=3, fused=0.03: Revenue was 4.82 million euro in 2025, up 11 percent."
MISSED = "- source=report.pdf, page=4, fused=0.02: Inverter failures caused 9 days of downtime at the Clifden site."
DRAFT = (
    "Revenue was 4.82 million euro in 2025【source=report.pdf, page=3】. "
    "The Clifden site lost 9 days to inverter failures."
)
REVISED = (
    "Revenue was 4.82 million euro in 2025【source=report.pdf, page=3】. "
    "Inverter failures caused 9 days of downtime at the Clifden site【source=report.pdf, page=4】."
)


def verify(answer, notes):
    return verify_grounding(route="rag", answer=answer, evidence=evidence_from_state({"rag_notes": notes}))


def first_report():
    report = verify(DRAFT, FIRST).model_dump(mode="json")
    assert rejected_sentences(report) == ["The Clifden site lost 9 days to inverter failures."]
    return report


async def run(search, rewritten=REVISED):
    calls = []

    async def rewrite(draft, question, rejected, notes):
        calls.append((rejected, notes))
        return rewritten

    graph = build_second_look(search, rewrite, verify)
    result = await graph.ainvoke(
        {"question": "How did 2025 go?", "draft": DRAFT, "rejected": rejected_sentences(first_report()),
         "notes": FIRST, "original": first_report()}
    )
    return result, calls


@pytest.mark.asyncio
async def test_a_page_the_first_search_missed_is_found_and_the_rewrite_kept():
    searched = []
    result, calls = await run(lambda sentence: searched.append(sentence) or [FIRST, MISSED])
    assert searched == ["The Clifden site lost 9 days to inverter failures."]
    assert result["new_passages"] == [MISSED]  # the page it already had is not counted again
    assert calls[0][1] == FIRST + "\n" + MISSED
    assert result["outcome"] == "revised" and result["report"]["action"] == "pass"


@pytest.mark.asyncio
async def test_no_new_pages_means_no_rewrite_and_no_model_call():
    result, calls = await run(lambda sentence: [FIRST])
    assert result["outcome"] == "no_new_evidence" and calls == []


@pytest.mark.asyncio
async def test_a_rewrite_that_checks_out_no_better_is_not_kept():
    result, _ = await run(lambda sentence: [MISSED], rewritten="The Clifden site was offline for 14 days.")
    assert result["outcome"] == "not_better"


def test_better_means_more_verified_claims_and_no_new_contradictions():
    old = {"supported_claims": 1, "contradicted_claims": 0}
    assert is_better(verify(REVISED, FIRST + "\n" + MISSED), old)
    assert not is_better(verify("Revenue was 5.10 million euro in 2025. Revenue was 4.82 million euro in 2025.", FIRST), old)


def test_the_main_graph_calls_it_only_when_needed(monkeypatch):
    failed = {"route": "rag", "grounding_action": "repair", "grounding_report": first_report()}
    monkeypatch.setattr(research, "GROUNDING_SECOND_LOOK", False)
    assert research._next_node_after_grounding(failed) == "grounding_repair_agent"
    monkeypatch.setattr(research, "GROUNDING_SECOND_LOOK", True)
    assert research._next_node_after_grounding(failed) == "second_look_agent"
    assert research._next_node_after_grounding({**failed, "grounding_action": "pass"}) == "evaluation_agent"
    # Web answers would need another approval to search again.
    assert research._next_node_after_grounding({**failed, "route": "web"}) == "grounding_repair_agent"
    assert research._next_node_after_grounding({**failed, "evidence_quality_report": {"action": "pass"}}) == (
        "grounding_repair_agent"
    )


@pytest.mark.asyncio
async def test_the_main_agent_keeps_the_better_answer_and_its_new_pages(monkeypatch):
    seen = {}

    def fake_search(query, limit, owner):
        seen["owner"] = owner
        return MISSED

    async def fake_llm(system, user, config, **kwargs):
        assert "Unverified sentences:" in user and "page=4" in user
        return REVISED

    monkeypatch.setattr(research, "search_local_knowledge", fake_search)
    monkeypatch.setattr(research, "_call_llm", fake_llm)
    state = {"route": "rag", "query": "How did 2025 go?", "final_response": DRAFT, "rag_notes": FIRST,
             "grounding_report": first_report()}
    update = await research.second_look_agent(state, {"configurable": {"user_id": "alice"}})
    assert seen["owner"] == "alice"
    assert update["grounding_action"] == "pass" and update["messages"][0].content == update["final_response"]
    assert "page=4" in update["rag_notes"] and "second_look:revised" in update["answer_source_meta"]
    assert update["second_look"] == {"outcome": "revised", "sentences": 1, "new_passages": 1,
                                     "supported_before": 1, "supported_after": 2}
    assert research._next_node_after_second_look({**state, **update}) == "evaluation_agent"


@pytest.mark.asyncio
async def test_a_failing_second_look_leaves_the_answer_to_the_usual_repair(monkeypatch):
    def broken_search(query, limit, owner):
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(research, "search_local_knowledge", broken_search)
    state = {"route": "rag", "final_response": DRAFT, "rag_notes": FIRST, "grounding_report": first_report(),
             "grounding_action": "repair"}
    update = await research.second_look_agent(state, {"configurable": {}})
    assert update == {"second_look": {"outcome": "error", "sentences": 1}}
    assert research._next_node_after_second_look({**state, **update}) == "grounding_repair_agent"
