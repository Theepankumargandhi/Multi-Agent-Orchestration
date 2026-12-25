"""Word overlap must not count a claim as supported by evidence that states the opposite."""
import pytest

from agent.grounding import evidence_from_state, repair_answer, verify_grounding


def _claim(claim: str, evidence: str):
    report = verify_grounding(route="rag", answer=claim, evidence=evidence_from_state({"rag_notes": evidence}))
    return report.claims[0]


@pytest.mark.parametrize(
    ("claim", "evidence", "kind"),
    [
        ("The model is available on Groq.", "The model is not available on Groq.", "negation"),
        ("This dependency is not safe to use.", "This dependency is safe to use in production.", "negation"),
        ("The API key is never stored on disk.", "The API key is stored on disk in plain text.", "negation"),
        ("The sandbox has network access.", "The sandbox has no network access.", "negation"),
        ("AgentForge does not use LangGraph.", "AgentForge uses LangGraph.", "negation"),
        ("The library was released in 2023.", "The library was released in 2025.", "numeric"),
        ("Python 3.11 is required.", "Python 3.12 is required for this release.", "numeric"),
        ("Requests are limited to 60 per minute.", "Requests are limited to 120 per minute.", "numeric"),
        ("Revenue fell 5% in 2024.", "Revenue rose 5% in 2024.", "opposite"),
        ("Error rates rose after the release.", "After the release, error rates dropped sharply.", "opposite"),
        ("The test suite passed on Windows.", "The test suite failed on Windows.", "opposite"),
        ("Memory is enabled by default.", "Memory is disabled by default.", "opposite"),
        ("The feature is enabled in production, but disabled in tests.", "The feature is disabled in production.",
         "opposite"),
        ("The factory opens in 2026 and the company expects to hire 500 engineers.",
         "The factory opens in 2026. The company expects to hire 350 engineers next year.", "numeric"),
    ],
)
def test_contradicting_evidence_is_not_support(claim, evidence, kind):
    assessment = _claim(claim, evidence)
    assert not assessment.supported
    assert assessment.contradiction == kind


@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("Revenue rose 5% in 2024.", "In 2024, revenue rose by 5%."),
        ("The API key is never stored on disk.", "The API key is never written to disk; it stays in memory."),
        ("Memory is disabled by default.", "By default, memory is disabled and must be enabled explicitly."),
        ("Tests failed before the fix and passed after it.",
         "Before the fix the tests failed; after the fix they passed."),
        ("The router does not send world facts to the knowledge graph.",
         "World facts are not sent to the knowledge graph by the router."),
        ("The ingestion stored 1,513 chunks.", "The ingestion stored 1513 chunks in 66 seconds."),
        ("Approval is required before web results are used.", "Web results are used only after approval."),
        # Found on real answers: a negation about other words is not a contradiction.
        ("The sandbox runs tests.", "The sandbox runs tests, not shell commands."),
        ("Evidence is missing or not independent enough.", "Evidence is absent or insufficiently independent."),
        ("Budget and cache isolation and rollback controls are in place.",
         "| Budget/cache isolation, routing artifacts and rollback controls | No provider load or failover |"),
        # Found on an uploaded report: one claim joining two sentences, each with its own number.
        ("Northwind plans to open a new factory in Porto, Portugal, in the second quarter of 2026 and expects "
         "to hire about 350 engineers that year.",
         "Outlook for 2026. Northwind plans to open a factory in Porto, Portugal, in the second quarter of 2026. "
         "The company expects to hire 350 engineers next year."),
    ],
)
def test_faithful_paraphrases_stay_supported(claim, evidence):
    assessment = _claim(claim, evidence)
    assert assessment.contradiction == ""
    assert assessment.supported


def test_citation_markers_and_retrieval_scores_are_not_compared_as_facts():
    # gpt-oss cites as "【source=..., page=22】"; RAG lines carry page and score numbers.
    claim = "Architecture decisions are documented in decisions.md【source=README.md, page=22】."
    evidence = "- source=docs/architecture/decisions.md, page=1, fused=0.0159, bm25=8.7: Architecture decisions are documented in decisions.md"
    assert _claim(claim, evidence).contradiction == ""


def test_one_contradiction_blocks_release_even_with_high_coverage():
    answer = (
        "AgentForge uses LangGraph for orchestration. The API uses FastAPI. The store uses SQLite. "
        "The cache uses Redis. AgentForge is not built on Python."
    )
    evidence = evidence_from_state({"rag_notes": (
        "AgentForge uses LangGraph for orchestration. The API uses FastAPI. The store uses SQLite. "
        "The cache uses Redis. AgentForge is built on Python."
    )})
    report = verify_grounding(route="rag", answer=answer, evidence=evidence)
    assert report.claim_coverage >= 0.8
    assert report.contradicted_claims == 1
    assert not report.passed and report.action == "repair"
    assert report.reason == "remove_contradicted_claims"
    repaired = repair_answer(report, evidence)
    assert "uses LangGraph" in repaired and "not built on Python" not in repaired


def test_other_figures_about_the_subject_do_not_contradict_a_claim_stated_elsewhere():
    # Found by the answer evaluation: two pages of one report, each its own evidence item.
    pages = (
        "- source=report.pdf, page=2, fused=0.03: Generation. Installed capacity grew from 18.4 MW to 23.1 MW "
        "during 2025.\n"
        "- source=report.pdf, page=5, fused=0.03: Outlook for 2026. The cooperative targets 30 MW of installed "
        "capacity by the end of 2026."
    )
    supported = _claim("Tidewater targets 30 MW of installed capacity by the end of 2026.", pages)
    assert supported.contradiction == "" and supported.supported
    # A figure no retrieved sentence states is still a contradiction.
    wrong = _claim("Tidewater targets 45 MW of installed capacity by the end of 2026.", pages)
    assert wrong.contradiction == "numeric" and not wrong.supported


def test_digits_grouped_with_spaces_are_one_number():
    evidence = "- source=README.md, page=8: | `MAX_UPLOAD_BYTES` | `10485760` | Largest file accepted by Upload a document. |"
    claim = _claim("The largest file accepted by Upload a document is 10 485 760 bytes.", evidence)
    assert claim.contradiction == "" and claim.supported
    from agent.grounding import _numbers

    # 10485760 bytes is also 10 MB.
    assert _numbers("10 485 760 bytes, or 2,340 homes") == {"10485760", "10", "2340"}
    # One plain space between two numbers keeps them apart.
    assert _numbers("chapter 3 100 pages") == {"3", "100"}


def test_repair_drops_citations_left_without_their_sentence():
    from agent.grounding import GroundingReport

    answer = "Tidewater uses Acme Bank【source=report.pdf, page=1】. 【source=report.pdf, page=4】"
    report = verify_grounding(route="rag", answer=answer, evidence=evidence_from_state(
        {"rag_notes": "- source=report.pdf, page=1: Tidewater has 14 staff. Tidewater uses Acme Bank for loans."}))
    assert isinstance(report, GroundingReport)
    repaired = repair_answer(report.model_copy(update={"action": "repair"}), [], answer)
    assert "【" not in repaired.replace("【source=report.pdf, page=1】", "")


REVENUE = "Revenue was 4.82 million euro in 2025, up 11 percent from 4.34 million euro in 2024."


@pytest.mark.parametrize(
    "claim",
    [
        # 4.82 - 4.34 = 0.48, at the precision the claim states it.
        "Revenue rose by 0.48 million euro from 2024 to 2025, an increase of 11 percent.",
        "Revenue was 4.82 million euro in 2025, up about 0.5 million euro on 2024.",
        # (4.82 - 4.34) / 4.34 = 11.06%.
        "Revenue grew 11.1% from 4.34 million euro in 2024 to 4.82 million euro in 2025.",
        # 4.82 + 4.34 = 9.16.
        "Revenue over 2024 and 2025 totalled 9.16 million euro combined.",
        # 4.82 / 4.34 = 1.11.
        "Revenue in 2025 was 1.11 times the 2024 revenue of 4.34 million euro.",
    ],
)
def test_figures_computed_from_the_evidence_are_supported(claim):
    assessment = _claim(claim, REVENUE)
    assert assessment.contradiction == ""
    assert assessment.supported


@pytest.mark.parametrize(
    "claim",
    [
        # Wrong arithmetic.
        "Revenue rose by 0.52 million euro from 2024 to 2025.",
        "Revenue grew 15% from 4.34 million euro in 2024 to 4.82 million euro in 2025.",
        # Right result, but the clause does not say it did that arithmetic.
        "Revenue was 0.48 million euro in 2025.",
        # A ratio needs "times"; a difference cannot pass as a ratio.
        "Revenue in 2025 was 0.48 times the 2024 revenue.",
        # Years are not operands: 2025 - 2024 = 1.
        "Revenue rose 1 million euro from 2024 to 2025.",
    ],
)
def test_wrong_or_unexplained_figures_are_still_contradictions(claim):
    assessment = _claim(claim, REVENUE)
    assert assessment.contradiction == "numeric"
    assert not assessment.supported


def test_operands_come_from_any_retrieved_sentence_about_the_subject():
    evidence = "Revenue was 4.82 million euro in 2025.\n\nIn 2024, revenue was 4.34 million euro."
    assessment = _claim("Revenue rose 0.48 million euro between 2024 and 2025.", evidence)
    assert assessment.supported


def test_percentage_points_come_from_two_percentages_not_from_amounts():
    evidence = "Grid curtailment rose to 7 percent of output in 2025, from 4 percent of output in 2024."
    assert _claim("Grid curtailment of output rose 3 percentage points from 2024 to 2025.", evidence).supported
    # 7 + 4 = 11 is not a share of output that was ever stated or implied by a change word here.
    assert _claim("Grid curtailment was 11 percent of output in 2025.", evidence).contradiction == "numeric"


PILOT = "The 2 MWh battery storage pilot was delayed to 2026 because grid connection permits were not issued in time."


@pytest.mark.parametrize(
    ("claim", "kept"),
    [
        ("The battery storage pilot was delayed because the supplier went bankrupt.", False),
        ("The battery storage pilot was delayed due to a shortage of batteries from China.", False),
        ("The battery storage pilot was delayed because grid connection permits were not issued in time.", True),
        ("The battery storage pilot was delayed because of late grid permits.", True),
        ("The battery storage pilot was delayed to 2026.", True),
    ],
)
def test_a_stated_reason_must_itself_be_in_the_evidence(claim, kept):
    assessment = _claim(claim, PILOT)
    assert assessment.supported is kept
    assert assessment.unsupported_reason is (not kept)


@pytest.mark.parametrize(
    ("claim", "evidence", "kept"),
    [
        # A correction agrees with the evidence; its opposite does not.
        ("Revenue did not fall in 2025.", "Revenue was 4.82 million euro in 2025, up 11 percent.", True),
        ("Revenue did not rise in 2025.", "Revenue was 4.82 million euro in 2025, up 11 percent.", False),
        ("Grid curtailment did not drop in 2025.", "Grid curtailment rose to 7 percent in 2025.", True),
        ("Grid curtailment dipped in 2025.", "Grid curtailment rose to 7 percent in 2025.", False),
        ("Tidewater had a net loss of 610,000 euro.", "The net surplus for the year was 610,000 euro.", False),
        ("Tidewater had no net loss in the year.", "The net surplus for the year was 610,000 euro.", True),
        ("Revenue did not really fall in 2025.", "Revenue was 4.82 million euro in 2025, up 11 percent.", True),
        # "up to" is a limit, not a rise.
        ("Uploads fell to 10 MB.", "Uploads can be up to 10 MB.", True),
        # Denying a value the evidence does not state.
        ("Backups are not kept for 7 days.", "Backups are kept for 35 days.", True),
        ("Backups are not kept for 35 days.", "Backups are kept for 35 days.", False),
        ("Files above 5 MB are not accepted.", "Files above 10 MB are not accepted.", False),
        ("Files are not stored in Germany; they are stored in Oslo.", "Files are stored in Oslo.", True),
        ("Files are not stored in Oslo; they are stored in Germany.", "Files are stored in Oslo.", False),
        ("Files are not stored in Oslo on weekends.", "Files are stored in Oslo.", False),
        # Double negatives, "failed to" and "not only".
        ("Web searches are not allowed without approval.", "Web searches need approval before they run.", True),
        ("The drill failed to restore the booking system.", "The drill restored the booking system.", False),
        ("Logging is not only enabled but encrypted.", "Logging is enabled and encrypted.", True),
    ],
)
def test_negation_is_read_together_with_what_it_negates(claim, evidence, kept):
    assessment = _claim(claim, evidence)
    assert not assessment.contradiction if kept else not assessment.supported


def test_a_claim_may_name_the_year_its_page_is_about():
    page = "Finances. Revenue was 4.82 million euro in 2025. The net surplus for the year was 610,000 euro."
    assert _claim("The net surplus was 610,000 euro in 2025.", page).supported
    assert _claim("The net surplus was 610,000 euro in 2023.", page).contradiction == "numeric"


def test_a_false_event_is_caught_when_its_reason_is_in_the_evidence():
    page = "Revenue was 4.82 million euro in 2025, up 11 percent. Grid curtailment rose and is the main risk to revenue."
    assessment = _claim("The dip in Tidewater's revenue in 2025 was linked to grid curtailment.", page)
    assert assessment.contradiction == "opposite"


@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        # Found in the live evaluation: a negation ends at a comma, quote or "while".
        ("Negation: one side is negated and the other is not, with the negation governing a word that the "
         "other side contains.",
         'Negation: one side is negated and the other is not, and the negation governs a word the other side '
         'contains ("not available" against "available").'),
        ("Numbers: the claim has a number that the sentence lacks, while the sentence states its own numbers.",
         "Numbers: the claim has a number the sentence lacks while the sentence states its own numbers."),
        # A size in bytes also states it in MB.
        ("The largest file you can upload is 10 MB.",
         "| `MAX_UPLOAD_BYTES` | `10485760` | Largest file you can upload (other requests keep a lower limit). |"),
    ],
)
def test_found_in_live_answers_and_not_a_contradiction(claim, evidence):
    assessment = _claim(claim, evidence)
    assert assessment.contradiction == ""


@pytest.mark.parametrize(
    ("claim", "evidence", "kind"),
    [
        ("The largest file you can upload is 20 MB.",
         "| `MAX_UPLOAD_BYTES` | `10485760` | Largest file you can upload. |", "numeric"),
        ("Memory is enabled, and it is not stored on disk.", "Memory is enabled, and it is stored on disk.", "negation"),
    ],
)
def test_the_narrower_scope_still_catches_contradictions(claim, evidence, kind):
    assert _claim(claim, evidence).contradiction == kind


REVENUE = "- source=report.pdf, page=3: Revenue rose to 4.82 million euro in 2025, up from 4.34 million in 2024."


@pytest.mark.parametrize(
    ("claim", "supported", "kind"),
    [
        # Found in the live evaluation: the correction itself was removed.
        ("The assumption that revenue fell in 2025 is incorrect.", True, ""),
        ("The premise that revenue rose in 2025 is wrong.", False, "negation"),
    ],
)
def test_a_rejected_assumption_is_judged_by_what_the_evidence_says_about_it(claim, supported, kind):
    assessment = _claim(claim, REVENUE)
    assert assessment.supported is supported and assessment.contradiction == kind
    assert assessment.claim == claim


def test_a_condition_is_not_a_statement():
    evidence = "Assets include uploaded documents, and long-term memory when it is enabled."
    assert _claim("Long-term memory is disabled by default in this project.", evidence).contradiction == ""
    assert _claim("Memory is enabled by default.", "Memory is disabled by default.").contradiction == "opposite"


def test_a_refusal_after_a_connective_is_not_a_claim():
    from agent.grounding import extract_claims

    assert extract_claims("Revenue was 4.82 million. Therefore, I cannot provide the figure for 2022.") == [
        "Revenue was 4.82 million."
    ]


def test_a_setting_name_is_not_a_statement():
    evidence = "| `GRAPH_WEB_HITL_ENABLED` | `true` | Ask before each web search. |"
    claim = "When `GRAPH_WEB_HITL_ENABLED` is disabled, the system skips the approval step."
    assert _claim(claim, evidence).contradiction == ""
    assert _claim("`GRAPH_WEB_HITL_ENABLED` is `false` by default.", evidence).contradiction == "opposite"


def test_a_quoted_example_in_a_source_is_not_evidence_for_the_claim_it_quotes():
    notes = (
        '- source=docs/checker.md, page=3, hybrid=0.03: "The pilot was delayed because the supplier went '
        'bankrupt" shares most of its words with the real reason, so word overlap alone scored it as supported.'
    )
    evidence = evidence_from_state({"rag_notes": notes})
    claim = verify_grounding(route="rag", answer="The pilot was delayed because the supplier went bankrupt.", evidence=evidence)
    assert not claim.claims[0].supported


def test_reported_speech_may_rest_on_a_quote():
    notes = '- source=news.html, page=1, hybrid=0.03: The chief executive said "we expect revenue to grow next year".'
    evidence = evidence_from_state({"rag_notes": notes})
    said = verify_grounding(route="rag", answer="The chief executive said they expect revenue to grow next year.", evidence=evidence)
    assert said.claims[0].supported
    stated = verify_grounding(route="rag", answer="Revenue will grow by ten percent next year.", evidence=evidence)
    assert not stated.claims[0].supported


@pytest.mark.parametrize(
    ("claim", "contradicted"),
    [
        ("Long-term memory is on by default.", True),
        ("Long-term memory is turned on by default.", True),
        ("Long-term memory is off by default.", False),
        ("Long-term memory is not on by default.", False),
    ],
)
def test_on_and_off_by_default_mean_enabled_and_disabled(claim, contradicted):
    notes = "- source=docs/memory.md, page=1, hybrid=0.03: Long-term memory is disabled by default."
    result = verify_grounding(route="rag", answer=claim, evidence=evidence_from_state({"rag_notes": notes}))
    assert bool(result.claims[0].contradiction) is contradicted


@pytest.mark.parametrize(
    ("claim", "kept"),
    [
        # A one-off amount does not support the same figure as a rate.
        ("The monthly hosting cost is about 2 cents.", False),
        ("Hosting costs about 2 cents per month.", False),
        ("A full run cost about 2 cents in December 2026.", True),
        # The same figure for the same period, in other words.
        ("Tavily allows 1,000 searches per month on the free tier.", True),
        ("Tavily's free tier is limited to 1,000 searches a day.", False),
    ],
)
def test_a_figure_given_per_period_needs_that_period_in_the_evidence(claim, kept):
    notes = (
        "- source=docs/eval.md, page=1, hybrid=0.03: With gpt-4o-mini a full run cost about 2 cents in December 2026. "
        "Hosting runs on the free tier. Tavily (free tier: 1,000 searches a month) is the primary search backend."
    )
    result = verify_grounding(route="rag", answer=claim, evidence=evidence_from_state({"rag_notes": notes}))
    assert result.claims[0].supported is kept
    assert (result.claims[0].unsupported_detail == "rate") is (not kept)


def test_a_monthly_report_is_not_a_rate():
    notes = "- source=ops.md, page=1, hybrid=0.03: The incident report lists 5 incidents at the Clifden site."
    result = verify_grounding(route="rag", answer="The monthly report lists 5 incidents at the Clifden site.", evidence=evidence_from_state({"rag_notes": notes}))
    assert result.claims[0].unsupported_detail != "rate"


SEARCH_BACKENDS = (
    "- source=README.md, page=9, hybrid=0.03: The project uses Tavily as the primary web search backend "
    "(free tier: 1,000 searches a month). If Tavily fails, the project falls back to free web search backends."
)


@pytest.mark.parametrize(
    ("claim", "kept"),
    [
        ("The project runs web searches automatically without asking the user.", False),
        ("Web searches run without your approval when Tavily is configured.", False),
        # Negated, it does not assert doing anything without asking.
        ("The project never runs a web search without asking first.", True),
        ("Tavily is the primary web search backend for the project.", True),
    ],
)
def test_doing_something_without_asking_must_be_in_the_evidence(claim, kept):
    result = verify_grounding(route="rag", answer=claim, evidence=evidence_from_state({"rag_notes": SEARCH_BACKENDS}))
    assert (result.claims[0].unsupported_detail == "without_asking") is (not kept)
    if not kept:
        assert not result.claims[0].supported


@pytest.mark.parametrize(
    ("evidence", "claim"),
    [
        ("Web searches by the assistant require approval from the team lead before they run.",
         "The assistant can run web searches without approval."),
        ("Tenants may keep one cat or dog with written permission; reptiles are not permitted.",
         "Tenants may keep a dog without asking anyone."),
        ("The project asks first before running a web search.",
         "The project runs a web search without asking the user."),
    ],
)
def test_without_asking_is_the_opposite_of_needing_approval(evidence, claim):
    notes = f"- source=guide.pdf, page=2, hybrid=0.03: {evidence}"
    result = verify_grounding(route="rag", answer=claim, evidence=evidence_from_state({"rag_notes": notes}))
    assert result.claims[0].contradiction in {"opposite", "negation"}
    assert not result.claims[0].supported


def test_rejecting_without_approval_is_a_supported_correction():
    notes = "- source=handbook.pdf, page=3, hybrid=0.03: Web searches by the assistant require approval from the team lead."
    answer = "The assumption that the assistant can search the web without approval is incorrect."
    claim = verify_grounding(route="rag", answer=answer, evidence=evidence_from_state({"rag_notes": notes})).claims[0]
    assert claim.supported and claim.unsupported_detail == ""


def test_evidence_that_says_without_asking_supports_the_claim():
    notes = "- source=docs/jobs.md, page=1, hybrid=0.03: Nightly backups run automatically without asking the operator."
    result = verify_grounding(route="rag", answer="Nightly backups run without asking the operator.", evidence=evidence_from_state({"rag_notes": notes}))
    assert result.claims[0].supported


def test_a_negated_rate_is_not_a_figure_claimed_for_that_period():
    notes = "- source=handbook.pdf, page=1, hybrid=0.03: The service desk is open from 07:30 to 18:00 on working days."
    result = verify_grounding(route="rag", answer="The service desk is not open 24 hours a day.", evidence=evidence_from_state({"rag_notes": notes}))
    assert result.claims[0].unsupported_detail != "rate"
