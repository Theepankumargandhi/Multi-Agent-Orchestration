"""Checking a pasted answer, against a fixed set of passages instead of a store."""

from agent import answer_check

REPORT = [
    "- source=report.pdf, page=3, fused=0.03: Revenue was 4.82 million euro in 2025, up 11 percent.",
    "- source=report.pdf, page=4, fused=0.02: Inverter failures caused 9 days of downtime at the Clifden site.",
    # A passage that starts inside a quoted example of a wrong claim.
    '- source=docs/checker.md, page=3, fused=0.02: er went bankrupt" shares most of its words with "the pilot '
    'was delayed because permits were not issued", so word overlap alone scored it as supported.',
]


def passages(query, limit):
    return REPORT


def test_each_sentence_gets_a_status_and_the_page_that_decides_it():
    answer = (
        "Thanks for asking! Revenue was 4.82 million euro in 2025. The Clifden site was offline for 14 days. "
        "The pilot was delayed because the supplier went bankrupt. Hope this helps!"
    )
    result = answer_check.check_answer(answer, "", passages)
    assert [(c["status"], c["contradiction"]) for c in result["claims"]] == [
        ("supported", None), ("contradicted", "numeric"), ("unsupported", None)
    ]
    assert result["claims"][1]["evidence"] == {
        "source": "report.pdf", "page": 4,
        "text": "Inverter failures caused 9 days of downtime at the Clifden site.",
    }
    # Only the answer's own supported sentence; no note from the app, no pleasantries.
    assert result["verified_answer"] == "Revenue was 4.82 million euro in 2025."
    assert result["verdict"] == "not_supported"


def test_pleasantries_alone_are_nothing_to_check():
    assert answer_check.check_answer("Thanks, that helps! Let me know if you need more.", "", passages)["verdict"] == "no_claims"


def test_only_the_first_twelve_claims_are_checked_and_the_rest_are_counted():
    answer = " ".join(f"Revenue was 4.82 million euro in 2025 and claim {n} holds." for n in range(15))
    result = answer_check.check_answer(answer, "", passages)
    assert result["total_claims"] == 12 and result["skipped_claims"] == 3
    assert "claim 12 holds" not in result["verified_answer"]


def test_a_missing_detail_is_named_with_the_passage_that_covers_the_rest():
    def costs(query, limit):
        return ["- source=docs/eval.md, page=1, fused=0.03: With gpt-4o-mini a full run cost about 2 cents in December 2026."]

    claim = answer_check.check_answer("The monthly hosting cost is about 2 cents.", "", costs)["claims"][0]
    assert (claim["status"], claim["unsupported_detail"]) == ("unsupported", "rate")
    assert claim["evidence"]["source"] == "docs/eval.md"
