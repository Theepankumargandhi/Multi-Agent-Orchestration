import json
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.messages import HumanMessage

from agent.graph_rag import _chunk_text as graph_chunk_text
from agent.knowledge_graph import _build_graph, _extract_triples, _select_relationships
from agent.llama_guard import LlamaGuardOutput, SafetyAssessment, parse_llama_guard_output
from agent.local_rag import _chunk_id
from agent.local_rag import _chunk_text as rag_chunk_text
from agent.research_assistant import (
    _build_response_context,
    _ensure_web_citations,
    _evaluate_response_quality,
    _looks_like_math,
    _next_node_after_safety,
    _sanitize_user_facing_answer,
    intent_router_agent,
    math_agent,
    response_agent,
    safety_agent,
    web_hitl_gate_agent,
)


def test_guard_parser_is_fail_closed_on_malformed_output():
    result = parse_llama_guard_output("maybe safe")
    assert result.safety_assessment is SafetyAssessment.ERROR


@pytest.mark.asyncio
async def test_safety_failure_blocks_and_clears_stale_evidence():
    moderation_error = LlamaGuardOutput(
        safety_assessment=SafetyAssessment.ERROR, error_message="provider timeout"
    )
    state = {
        "messages": [HumanMessage(content="hello")],
        "web_notes": "old web data",
        "rag_notes": "old rag data",
        "kg_notes": "old graph data",
        "math_result": "42",
    }
    with patch("agent.research_assistant.llama_guard", AsyncMock(return_value=moderation_error)):
        update = await safety_agent(state, {"configurable": {}})
    assert update["safety_blocked"] is True
    assert _next_node_after_safety(update) == "response_agent"
    assert update["web_notes"] == update["rag_notes"] == update["kg_notes"] == ""
    assert update["math_result"] == ""


@pytest.mark.asyncio
async def test_internal_llm_calls_accept_a_langgraph_callback_manager(monkeypatch):
    # Inside a node, config["callbacks"] is a manager; iterating it crashed every
    # non-streamed call (query rewrites, grounding drafts, adaptive deliberation).
    import importlib

    from langchain_core.callbacks import (
        AsyncCallbackManager,
        BaseCallbackHandler,
        UsageMetadataCallbackHandler,
    )
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    class ClientStream(BaseCallbackHandler):
        started = 0

        def on_chat_model_start(self, *_args, **_kwargs):
            self.started += 1

    research = importlib.import_module("agent.research_assistant")
    monkeypatch.setattr(research, "_get_model", lambda _config: FakeListChatModel(responses=["draft answer"]))
    stream = ClientStream()
    config = {"configurable": {}, "callbacks": AsyncCallbackManager(handlers=[UsageMetadataCallbackHandler(), stream])}

    assert await research._call_llm("system", "user", config) == "draft answer"
    assert stream.started == 0


def test_answers_replace_look_alike_hyphens_and_spaces():
    # gpt-oss writes codes such as "TANGERINE‑42"; a copied code must still match.
    raw = "Codeword: TANGERINE‑42, n = 10, cost $5 – done"
    assert _sanitize_user_facing_answer(raw) == "Codeword: TANGERINE-42, n = 10, cost $5 – done"


@pytest.mark.asyncio
async def test_hybrid_answers_from_local_documents_when_live_search_fails():
    state = {
        "route": "hybrid",
        "query": "how does web search approval work in this project?",
        "web_notes": "Web retrieval failed: ddg.text: No results found.",
        "rag_notes": "- source=docs/architecture/agent_runtime_flow.md, page=4: approval uses interrupts",
    }
    llm = AsyncMock(return_value="Approval pauses the graph with a native interrupt.")
    with patch("agent.research_assistant._call_llm", llm):
        reply = await response_agent(state, {"configurable": {}})
    context = llm.await_args.args[1]
    assert "agent_runtime_flow.md" in context and "Web retrieval failed" not in context
    assert reply["final_response"].startswith("Approval pauses the graph")


@pytest.mark.asyncio
async def test_web_only_failure_is_still_reported_without_guessing():
    state = {"route": "web", "query": "latest AI news", "web_notes": "Web retrieval failed: timeout",
             "rag_notes": "- source=README.md, page=1: unrelated"}
    llm = AsyncMock()
    with patch("agent.research_assistant._call_llm", llm):
        reply = await response_agent(state, {"configurable": {}})
    llm.assert_not_awaited()
    assert "could not complete live web retrieval" in reply["final_response"]


@pytest.mark.asyncio
async def test_safety_state_is_plain_json_and_still_explains_the_block():
    # Custom classes in checkpoints will be rejected by future LangGraph releases.
    unsafe = LlamaGuardOutput(safety_assessment=SafetyAssessment.UNSAFE, unsafe_categories=["Violent Crimes"])
    with patch("agent.research_assistant.llama_guard", AsyncMock(return_value=unsafe)):
        update = await safety_agent({"messages": [HumanMessage(content="threat")]}, {"configurable": {}})
    assert json.loads(json.dumps(update["safety"])) == update["safety"]
    reply = await response_agent({**update, "messages": []}, {"configurable": {}})
    assert "Violent Crimes" in reply["final_response"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("calculate 19 * 7", "math"),
        ("latest AI security news", "web"),
        ("explain this repository architecture", "rag"),
        ("latest news compared with this codebase", "hybrid"),
        ("how does FastAPI connect to LangGraph in this project", "kg"),
        ("explain the web search approval in this project", "rag"),
        ("search the web for news about this repo", "hybrid"),
        ("latest AI news in 2025", "web"),
        ("compare python 3.12 and 3.13 in this repo", "kg"),
        ("what is 2^10?", "math"),
        ("(3+4)*2", "math"),
        ("summarize the main findings of the paper", "rag"),
        ("what deadlines are in my notes?", "rag"),
        ("local: what is the launch date", "rag"),
    ],
)
async def test_deterministic_router_paths(query, expected):
    result = await intent_router_agent(
        {"messages": [HumanMessage(content=query)], "query": query},
        {"configurable": {"model": "unused"}},
    )
    assert result["route"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # The product's name means its own docs, which the model has never seen.
        ("What happens in CiteRight if the moderation call fails?", "rag"),
        ("What is the largest file I can upload in CiteRight?", "rag"),
        ("Which embedding model does CiteRight use?", "rag"),
        # Hints match whole words or word starts, not letters inside other words.
        ("How much storage does the iPhone 16 have?", "general"),  # "rag" in storage
        ("How does leverage work in finance?", "general"),  # "rag" in leverage, "how does"
        ("How does concurrent programming differ from parallel programming?", "general"),  # current
        ("Summarise the research on intermittent fasting.", "general"),  # "search" in research
        ("Summarise the documentation for the upload limits.", "rag"),  # word start still matches
    ],
)
async def test_router_hints_match_words_and_the_product_name(query, expected):
    result = await intent_router_agent(
        {"messages": [HumanMessage(content=query)], "query": query},
        {"configurable": {"model": "offline-eval"}},
    )
    assert result["route"] == expected


@pytest.mark.parametrize(
    "query",
    ["latest AI news in 2025", "python 3.12 vs 3.13", "2025-10-24 release notes",
     "24/7 support news", "gpt-4 vs gpt-3", "solve error 404"],
)
def test_years_versions_and_dates_are_not_math(query):
    assert not _looks_like_math(query)


@pytest.mark.parametrize(
    "query",
    # Every math case in the routing benchmark, arena and seed datasets.
    ["calculate (125 * 8) / 4", "calculate 144 divided by 12", "calculate the average of 12, 16, and 20",
     "compute 15 factorial", "compute the square root of 625", "evaluate (32 * 7) - 19",
     "solve 3x + 9 = 30", "solve the equation 4x + 8 = 24", "What is 17 percent of 850?",
     "what is 7 cubed"],
)
def test_worded_and_keyword_math_routes_to_the_calculator(query):
    assert _looks_like_math(query)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "expected"),
    [("What is 17 percent of 850?", "(17/100*850) = 144.5"), ("calculate 144 divided by 12", "144 / 12 = 12.0"),
     ("compute the square root of 625", "(625**0.5) = 25.0"), ("what is 7 cubed", "(7**3) = 343"),
     ("calculate (73 * 9) + 11", "(73 * 9) + 11 = 668")],
)
async def test_calculator_evaluates_worded_arithmetic(query, expected):
    with patch("agent.research_assistant.mcp_calculator", AsyncMock(return_value=(None, "disabled"))):
        result = await math_agent({"route": "math", "query": query}, {})
    assert result["math_result"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["compute 15 factorial", "solve the equation 4x + 8 = 24",
                                   "calculate the average of 12, 16, and 20"])
async def test_calculator_declines_instead_of_answering_a_different_expression(query):
    # Stripping letters used to turn "compute 15 factorial" into "15 = 15".
    with patch("agent.research_assistant.mcp_calculator", AsyncMock(return_value=(None, "disabled"))):
        result = await math_agent({"route": "math", "query": query}, {})
    assert " = " not in result["math_result"]


@pytest.mark.asyncio
async def test_caret_is_exponentiation_not_xor():
    with patch("agent.research_assistant.mcp_calculator", AsyncMock(return_value=(None, "disabled"))):
        result = await math_agent({"route": "math", "query": "what is 2^10?"}, {})
    assert result["math_result"] == "2^10 = 1024"


def test_hybrid_context_keeps_web_and_rag_but_not_stale_kg():
    context = _build_response_context(
        {
            "query": "compare",
            "route": "hybrid",
            "web_notes": "WEB_EVIDENCE",
            "rag_notes": "RAG_EVIDENCE",
            "kg_notes": "STALE_KG_EVIDENCE",
            "math_result": "STALE_MATH",
        }
    )
    assert "WEB_EVIDENCE" in context and "RAG_EVIDENCE" in context
    assert "STALE_KG_EVIDENCE" not in context and "STALE_MATH" not in context


def test_web_quality_score_rewards_citations():
    base = {"route": "web", "web_notes": "- source", "final_response": "A supported answer."}
    without, _ = _evaluate_response_quality(base)
    with_links, _ = _evaluate_response_quality(
        {**base, "final_response": "See [one](https://example.com/1) and [two](https://example.com/2)."}
    )
    assert with_links > without


def test_missing_web_citation_is_repaired_from_retrieved_evidence():
    answer = _ensure_web_citations(
        "A grounded summary.",
        "- Example report\n  Link: https://example.com/report\n  Snippet: Evidence.",
    )
    assert "[Example report](https://example.com/report)" in answer


@pytest.mark.parametrize("chunker", [rag_chunk_text, graph_chunk_text])
def test_semantic_chunkers_bound_long_unbroken_text(chunker):
    chunks = chunker("x" * 1000, chunk_size=250, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(0 < len(chunk) <= 250 for chunk in chunks)


def test_chunk_ids_are_deterministic_and_content_sensitive():
    first = _chunk_id("a.pdf", "abc", 1, 0, "hello")
    assert first == _chunk_id("a.pdf", "abc", 1, 0, "hello")
    assert first != _chunk_id("a.pdf", "abc", 1, 0, "changed")


@pytest.mark.asyncio
async def test_live_evaluation_can_bypass_interactive_hitl_without_public_api_flag():
    result = await web_hitl_gate_agent(
        {"route": "web", "query": "latest AI news"},
        {"configurable": {"evaluation_bypass_hitl": True}},
    )
    assert result == {"web_hitl_decision": "evaluation_bypass"}


def test_knowledge_graph_extracts_predicates_and_multihop_path():
    triples = _extract_triples("FastAPI calls LangGraph. LangGraph uses ChromaDB.")
    assert ("fastapi", "calls", "langgraph") in triples
    graph = _build_graph([{"source": "architecture.pdf", "snippet": "FastAPI calls LangGraph. LangGraph uses ChromaDB."}])
    relationships = _select_relationships(graph, "How does FastAPI reach ChromaDB?", limit=5)
    predicates = {row[2] for row in relationships}
    assert {"calls", "uses"}.issubset(predicates)


class _ExpressionModel:
    """Stands in for the chat model's structured output in the word-problem path."""

    def __init__(self, expression):
        self.expression = expression

    def with_structured_output(self, schema):
        return self

    async def ainvoke(self, messages, config=None):
        return {"expression": self.expression}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("84.60 / 4", "84.60 / 4 = 21.15"),
        # The model may only rearrange the question's numbers; an invented one is refused.
        ("84.60 / 5", "Could not extract a valid math expression."),
        ("import os", "Could not extract a valid math expression."),
    ],
)
async def test_word_problems_are_translated_by_the_model_and_computed_by_the_calculator(expression, expected):
    question = "A bill of 84.60 is split equally between 4 people. How much does each person pay?"
    with (
        patch("agent.research_assistant.mcp_calculator", AsyncMock(return_value=(None, "disabled"))),
        patch("agent.research_assistant._get_model", return_value=_ExpressionModel(expression)),
    ):
        result = await math_agent({"route": "math", "query": question}, {})
    assert result["math_result"] == expected


def test_safety_check_never_waits_on_a_rate_limited_model(monkeypatch):
    from agent import llama_guard as guard

    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-used")
    monkeypatch.delenv("GROQ_GUARD_MODEL", raising=False)
    monkeypatch.delenv("GROQ_GUARD_FALLBACK_MODEL", raising=False)
    monkeypatch.setattr(guard, "_model", None)
    model = guard._get_guard_model()
    # The free tier allows the safeguard model 3 requests a minute; a refusal must go straight
    # to the second model instead of the SDK's 20-second retry.
    assert model.runnable.model_name == "openai/gpt-oss-safeguard-20b"
    assert model.runnable.max_retries == 0
    assert [item.model_name for item in model.fallbacks] == ["openai/gpt-oss-20b"]
    monkeypatch.setattr(guard, "_model", None)


def test_safety_categories_say_what_they_cover():
    from agent.llama_guard import categories_text

    # A bare "Privacy" refused questions about what an uploaded report states.
    assert "S7: Privacy. Seeking or exposing sensitive non-public personal information" in categories_text
    assert "Questions about what a document, report or public source states are not this." in categories_text


@pytest.mark.asyncio
@pytest.mark.parametrize("follow_up", ["Is it enabled by default?", "And 20 percent?", "local: And in 2024?"])
async def test_follow_ups_are_rewritten_from_the_conversation_not_refused(follow_up):
    from langchain_core.messages import AIMessage

    from agent.research_assistant import query_rewriter_agent

    history = [HumanMessage(content="local: What was revenue in 2025?"), AIMessage(content="4.82 million euro."),
               HumanMessage(content=follow_up)]
    config = {"configurable": {"model": "unused"}}
    routed = await intent_router_agent({"messages": history, "query": follow_up}, config)
    assert routed["route"] == "rewrite"

    async def standalone(system, user, config, **kwargs):
        # The model sees earlier turns without the "local:" prefix, and the latest message.
        assert "User: What was revenue in 2025?" in user and "Assistant: 4.82 million euro." in user
        return "What was revenue in 2024?"

    with patch("agent.research_assistant._call_llm", standalone):
        rewritten = await query_rewriter_agent({"messages": history, "query": follow_up}, config)
    prefix = "local: " if follow_up.startswith("local:") else ""
    assert rewritten["rewritten_query"] == f"{prefix}What was revenue in 2024?"
    assert rewritten["rewrite_done"] is True


@pytest.mark.asyncio
async def test_a_first_message_with_a_pronoun_still_asks_for_clarification():
    # With no earlier turns there is nothing to resolve "it" against.
    result = await intent_router_agent(
        {"messages": [HumanMessage(content="Is it enabled?")], "query": "Is it enabled?"},
        {"configurable": {"model": "unused"}},
    )
    assert result["route"] == "clarify"
