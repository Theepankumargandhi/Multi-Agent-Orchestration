"""The optional meaning model may overrule the grounding rules only where it is sure and they are weak."""
import hashlib

import pytest

from agent import meaning
from agent.grounding import evidence_from_state, fragment_is_supported, repair_answer, verify_grounding
from agent.meaning import Opinion, plain_claim

STAFF = "- source=coop_report.pdf, page=4, hybrid=0.0300: The cooperative employs fourteen staff in two offices."


class FakeModel:
    """Returns fixed scores and records what it was asked."""

    def __init__(self, entailment=0.0, contradiction=0.0):
        self.entailment, self.contradiction, self.asked = entailment, contradiction, []

    def __call__(self, claim, sentences):
        self.asked.append((claim, sentences))
        if not sentences:
            return None
        best = sentences[0].evidence_id
        return Opinion(self.entailment, best, self.contradiction, best)


def _verify(claim, model, notes=STAFF, route="rag", field="rag_notes"):
    return verify_grounding(route=route, answer=claim, evidence=evidence_from_state({field: notes}), meaning=model)


def test_a_sure_model_keeps_a_paraphrase_the_rules_reject():
    claim = "Around a dozen people work there."
    assert not _verify(claim, None).claims[0].supported
    report = _verify(claim, FakeModel(entailment=0.95))
    assert report.passed and report.claims[0].supported
    assert report.claims[0].decided_by == "meaning"
    assert report.policy_version.endswith("+meaning")
    assert not _verify(claim, FakeModel(entailment=0.85)).claims[0].supported


def test_a_sure_model_blocks_a_wrong_claim_the_rules_accept():
    claim = "The cooperative employs staff in many offices."
    assert _verify(claim, None).claims[0].supported
    report = _verify(claim, FakeModel(contradiction=0.99))
    assert report.contradicted_claims == 1 and not report.passed
    assert report.claims[0].contradiction == "meaning"
    assert report.claims[0].contradiction_evidence_id
    # Not when it is less sure, or when another sentence supports the claim.
    assert _verify(claim, FakeModel(contradiction=0.95)).passed
    assert _verify(claim, FakeModel(contradiction=0.99, entailment=0.6)).passed


def test_the_streamed_sentence_and_the_final_check_agree():
    claim = "The cooperative employs staff in many offices."
    evidence = evidence_from_state({"rag_notes": STAFF})
    assert fragment_is_supported(claim, evidence)
    assert not fragment_is_supported(claim, evidence, meaning=FakeModel(contradiction=0.99))


@pytest.mark.parametrize(
    "claim",
    [
        "The cooperative does not employ fourteen staff.",  # the rules found a contradiction
        "People work there [source](https://fake.example/x).",  # a citation that was not retrieved
        "Around 15 people work there.",  # a figure the evidence does not state
    ],
)
def test_the_model_cannot_rescue_what_the_rules_are_better_at(claim):
    model = FakeModel(entailment=0.99)
    assert not _verify(claim, model).claims[0].supported
    assert not model.asked


def test_a_sentence_about_the_evidence_is_never_blocked():
    claim = "The cooperative report does not give a reason for the staff in two offices."
    assert _verify(claim, None).passed
    assert _verify(claim, FakeModel(contradiction=0.99)).passed


def test_a_table_row_never_blocks_a_claim():
    table = "- source=README.md, page=1, hybrid=0.0300: | `WEB_APPROVAL` | `true` | Ask before each web search. |"
    claim = "With web approval off, each web search runs straight away."
    assert _verify(claim, None, table).passed
    assert _verify(claim, FakeModel(contradiction=0.99), table).passed


def test_graph_and_math_evidence_is_left_to_the_rules():
    model = FakeModel(contradiction=0.99)
    assert _verify("The result of 19 multiplied by 7 is 133.", model, "19 * 7 = 133", "math", "math_result").passed
    assert all(not sentences for _, sentences in model.asked)


def test_a_failing_model_leaves_the_rules_in_charge():
    def broken(claim, sentences):
        raise RuntimeError("model crashed")

    assert _verify("The cooperative employs fourteen staff.", broken).passed


def test_repair_drops_the_sentence_the_model_blocked():
    answer = "The cooperative employs fourteen staff. The cooperative employs staff in many offices."
    evidence = evidence_from_state({"rag_notes": STAFF})

    def model(claim, sentences):
        return Opinion(0.0, "", 0.99 if "many" in claim else 0.0, sentences[0].evidence_id)

    repaired = repair_answer(
        verify_grounding(route="rag", answer=answer, evidence=evidence, meaning=model), evidence, answer
    )
    assert "fourteen" in repaired and "many" not in repaired


@pytest.mark.parametrize(
    ("claim", "plain"),
    [
        ("According to the annual report, revenue rose in 2025.", "Revenue rose in 2025."),
        ("The report states that **revenue rose**【source=a.pdf, page=2】.", "Revenue rose."),
        # Without its lead-in this would say the opposite.
        ("The documentation does not indicate that the drill failed.",
         "The documentation does not indicate that the drill failed."),
        ("The documentation doesn’t say that the drill failed.", "The documentation doesn't say that the drill failed."),
    ],
)
def test_a_lead_in_is_removed_only_when_it_does_not_change_the_meaning(claim, plain):
    assert plain_claim(claim) == plain


def test_off_by_default_and_a_missing_model_is_not_an_error(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(meaning, "_loaded", {})
    monkeypatch.setenv("GROUNDING_MEANING_MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("GROUNDING_MEANING_CHECK", raising=False)
    assert meaning.configured_meaning_check() is None
    assert not caplog.records
    monkeypatch.setenv("GROUNDING_MEANING_CHECK", "true")
    assert meaning.configured_meaning_check() is None
    assert meaning.configured_meaning_check() is None
    warnings = [record for record in caplog.records if "meaning_check_unavailable" in record.message]
    assert len(warnings) == 1 and "download_meaning_model" in warnings[0].message


def test_download_installs_only_files_with_the_published_checksum(monkeypatch, tmp_path):
    class Response:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, _size):
            yield self.body

    served = {"body": b"the model"}
    urls = []
    monkeypatch.setattr(
        "requests.get", lambda url, **_: urls.append(url) or Response(served["body"])
    )
    monkeypatch.setattr(
        meaning, "MODEL_FILES", {"model.onnx": ("onnx/m.onnx", hashlib.sha256(b"the model").hexdigest())}
    )
    meaning.download_model(tmp_path)
    meaning.download_model(tmp_path)  # already there, so not fetched again
    assert (tmp_path / "model.onnx").read_bytes() == b"the model"
    assert len(urls) == 1 and meaning.MODEL_REVISION in urls[0]

    (tmp_path / "model.onnx").unlink()
    served["body"] = b"something else"
    with pytest.raises(RuntimeError, match="checksum"):
        meaning.download_model(tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(
    not (meaning.model_dir() / "model.onnx").is_file(), reason="run scripts/download_meaning_model.py first"
)
def test_the_real_model_on_labelled_claims():
    from evals.meaning_evaluation import evaluate, load_sets

    results, _ = evaluate([item for item in load_sets() if item["split"] == "held_out"], meaning.load_meaning_model())
    for row in results:
        # It may only improve on the rules: no correct claim newly blocked, no wrong one newly released.
        if row["label"] == "supported":
            assert row["kept"] or not row["rules_kept"], row["claim"]
        else:
            assert not row["kept"] or row["rules_kept"], row["claim"]
    right = sum(row["kept"] == (row["label"] == "supported") for row in results)
    assert right >= 72  # of 96; the rules alone get 41
