"""CiteRight's MCP tools, against a fixed set of passages instead of a store."""

import asyncio

import pytest

from agent import citeright_mcp as mcp_server

PASSAGES = [
    "- source=report.pdf, page=3, fused=0.03, bm25=4.1, vector=0.8: Revenue was 4.82 million euro in 2025, "
    "up 11 percent from 4.34 million euro in 2024.",
    "- source=report.pdf, page=2, fused=0.02, bm25=3.0, vector=0.7: The Clifden site was offline for 9 days "
    "after an inverter failure.",
    "- source=report.pdf, page=4, fused=0.02, bm25=2.2, vector=0.6: The battery storage pilot is not "
    "approved yet because the permit is still pending.",
]


@pytest.fixture(autouse=True)
def fixed_passages(monkeypatch):
    queries = []

    def fake(query, limit):
        queries.append(query)
        return PASSAGES[:limit]

    monkeypatch.setattr(mcp_server, "_passages", fake)
    return queries


def test_search_returns_file_page_and_text():
    results = mcp_server.search_documents("revenue", limit=2)
    assert results[0] == {
        "source": "report.pdf",
        "page": 3,
        "text": "Revenue was 4.82 million euro in 2025, up 11 percent from 4.34 million euro in 2024.",
    }
    assert len(results) == 2
    assert mcp_server.search_documents("   ") == []


def test_each_claim_is_marked_with_the_passage_that_decides_it(fixed_passages):
    answer = (
        "Revenue was 4.82 million euro in 2025, up 0.48 million euro from 2024. "
        "The Clifden site was offline for 12 days after an inverter failure. "
        "The battery storage pilot is approved and running. "
        "Tidewater plans to open an office in Oslo next spring."
    )
    result = mcp_server.check_answer(answer, question="How did Tidewater do in 2025?")

    statuses = [(item["status"], item["contradiction"]) for item in result["claims"]]
    assert statuses == [
        ("supported", None),  # 0.48 is computed from 4.82 and 4.34
        ("contradicted", "numeric"),  # 9 days, not 12
        ("contradicted", "negation"),  # "not approved yet"
        ("unsupported", None),  # the documents never mention Oslo
    ]
    assert result["claims"][1]["evidence"]["page"] == 2
    assert result["claims"][2]["evidence"]["page"] == 4
    assert result["claims"][3]["evidence"] is None
    # Fewer than half the claims hold up, but the one that does is still returned.
    assert result["verdict"] == "not_supported"
    assert result["contradicted_claims"] == 2
    assert "0.48 million" in result["verified_answer"]
    assert "12 days" not in result["verified_answer"] and "Oslo" not in result["verified_answer"]
    # Evidence is retrieved for the question and for every claim.
    assert fixed_passages[0] == "How did Tidewater do in 2025?" and len(fixed_passages) == 5


def test_a_fully_supported_answer_comes_back_unchanged():
    answer = "The Clifden site was offline for 9 days after an inverter failure."
    result = mcp_server.check_answer(answer)
    assert result["verdict"] == "supported"
    assert result["verified_answer"] == answer


def test_an_answer_without_claims_is_not_checked():
    assert mcp_server.check_answer("Hi!")["verdict"] == "no_claims"


def test_add_document_reports_missing_and_unsupported_files(tmp_path):
    assert "No file" in mcp_server.add_document(str(tmp_path / "missing.pdf"))["error"]
    image = tmp_path / "photo.png"
    image.write_bytes(b"\x89PNG")
    assert "PDF, Markdown or text" in mcp_server.add_document(str(image))["error"]


def test_the_server_lists_all_four_tools():
    names = {tool.name for tool in asyncio.run(mcp_server.server.list_tools())}
    assert names == {"search_documents", "check_answer", "add_document", "list_documents"}
