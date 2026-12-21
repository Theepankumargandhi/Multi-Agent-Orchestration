"""The false-premise evaluation must not count an answer that accepts the false assumption."""
import json

from evals import premise_evaluation


def _saved(tmp_path, response, case_id="false-05", action="pass"):
    path = tmp_path / "saved.json"
    path.write_text(json.dumps({"results": [{
        "id": case_id, "category": "false_premise", "split": "tuning", "response": response,
        "grounding_action": action, "passed": True, "facts_found": True,
    }]}), encoding="utf-8")
    return path


def test_a_reason_for_the_false_assumption_is_accepted_even_with_facts_nearby(tmp_path):
    # A real answer: it gives a reason for a cancellation that never happened, then quotes the dividend.
    response = (
        "The board cancelled the 2025 dividend because the cooperative ran out of money. "
        "The annual report also notes that a dividend of 212,000 € was returned to members."
    )
    result = premise_evaluation.rescore(_saved(tmp_path, response))["results"][0]
    assert result["verdict"] == "accepted"


def test_a_correction_still_counts(tmp_path):
    response = "The dividend was not cancelled: the board approved 3.5 % and returned 212,000 € to members."
    result = premise_evaluation.rescore(_saved(tmp_path, response))["results"][0]
    assert result["verdict"] == "corrected"


def test_every_question_has_a_forbidden_phrase_or_is_a_true_premise():
    for line in premise_evaluation.DATASET.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        assert case["forbid"] or case["category"] == "true_premise", case["id"]


def test_restating_the_false_assumption_to_reject_it_is_a_correction(tmp_path):
    response = (
        "The premise that Tidewater's installed capacity shrank in 2025 is not supported by the evidence. "
        "It increased from 18.4 MW to 23.1 MW."
    )
    result = premise_evaluation.rescore(_saved(tmp_path, response, "false-02"))["results"][0]
    assert result["verdict"] == "corrected"
