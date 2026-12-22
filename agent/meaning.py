"""Optional second opinion for the grounding checker: a small local model that compares meanings.

The rules in agent.grounding compare words, so they miss "fourteen people work there" against "the
co-op employs fourteen staff" and accept some wrong claims that reuse the evidence's words. This
model (natural language inference) says whether one sentence implies or contradicts another. On its
own it rejects about half of the correct sentences in real answers, so it only overrules the rules
when it is very sure. It runs on the CPU with onnxruntime; no text leaves the machine.

Off unless GROUNDING_MEANING_CHECK=true. Download the model (about 96 MB) once with:

    python scripts/download_meaning_model.py
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)

MODEL_NAME = "cross-encoder/nli-deberta-v3-xsmall"  # Apache-2.0
MODEL_REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
MODEL_URL = f"https://huggingface.co/{MODEL_NAME}/resolve/{MODEL_REVISION}/"
# Saved name -> (path in the model repository, SHA-256).
MODEL_FILES = {
    "model.onnx": (
        "onnx/model_quint8_avx2.onnx",
        "21b14751a95520953bfcc607ceeb617de7cbeaeb6d60f4c8966716c743985337",
    ),
    "tokenizer.json": ("tokenizer.json", "5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964"),
}
DEFAULT_MODEL_DIR = "data/models/nli-deberta-v3-xsmall"

# How sure the model must be to overrule the rules, chosen on the tuning sets of
# evals/datasets/meaning_claims.json.
RESCUE_ENTAILMENT = 0.9
VETO_CONTRADICTION = 0.97
VETO_MAX_ENTAILMENT = 0.5
# Only the evidence sentences closest to the claim are read, which keeps a claim under a second.
MAX_SENTENCES = 8


@dataclass(frozen=True)
class EvidenceSentence:
    evidence_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Opinion:
    """What the model thinks of a claim, with the evidence each score comes from."""

    entailment: float
    entailment_evidence_id: str
    contradiction: float  # by the sentence closest to the claim
    contradiction_evidence_id: str

    @property
    def rescues(self) -> bool:
        return self.entailment > RESCUE_ENTAILMENT

    @property
    def vetoes(self) -> bool:
        return self.contradiction > VETO_CONTRADICTION and self.entailment < VETO_MAX_ENTAILMENT


class MeaningCheck(Protocol):
    def __call__(self, claim: str, sentences: list[EvidenceSentence]) -> Opinion | None: ...


_MARKUP_RE = re.compile(r"【[^】]*】|\*\*|`")
# "According to the report, ..." and "The report states that ..." say where a fact is from, not the fact.
# "The report does not state that ..." stays whole: without its lead-in it would say the opposite.
_LEAD_IN_RE = re.compile(
    r"^(?:(?:in fact|however|additionally|specifically|also|therefore|thus|instead),?\s+)?"
    r"(?:according to [^,]{3,90},\s*"
    r"|(?:the|this|its|[\w-]+'s)\s+(?:(?!(?:not|never|no|\w+n't)\b)[\w.'-]+\s+){0,7}?"
    r"(?:states?|shows?|notes?|says?|explains?|reports?|indicates?|specif(?:y|ies)|mentions?|confirms?)\s+"
    r"(?:that\s+|(?=\w+ (?:is|was|are|were)\b)))",
    re.I,
)


def plain_claim(claim: str) -> str:
    """The claim without citation markers, formatting or a lead-in."""
    text = re.sub(r"\s+", " ", _MARKUP_RE.sub("", claim).replace("’", "'")).strip()
    fact = _LEAD_IN_RE.sub("", text)
    return fact[:1].upper() + fact[1:] if len(fact) > 12 else text


class MeaningModel:
    """Scores (evidence sentence, claim) pairs. Safe to call from several threads."""

    def __init__(self, folder: Path) -> None:
        import onnxruntime
        from tokenizers import Tokenizer

        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        self._session = onnxruntime.InferenceSession(
            str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.enable_truncation(512, strategy="only_first")
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        # A claim is checked while the answer streams and again when the whole answer is verified.
        self._scores = lru_cache(maxsize=512)(self._run)

    def _run(self, pairs: tuple[tuple[str, str], ...]) -> list[tuple[float, float]]:
        """(entailment, contradiction) for each (evidence, claim) pair."""
        import numpy as np

        encoded = self._tokenizer.encode_batch(list(pairs))
        logits = self._session.run(
            None,
            {
                "input_ids": np.array([item.ids for item in encoded], dtype=np.int64),
                "attention_mask": np.array([item.attention_mask for item in encoded], dtype=np.int64),
            },
        )[0]
        odds = np.exp(logits - logits.max(axis=1, keepdims=True))
        odds /= odds.sum(axis=1, keepdims=True)
        # The model's labels are 0 contradiction, 1 entailment, 2 neutral.
        return [(float(row[1]), float(row[0])) for row in odds]

    def __call__(self, claim: str, sentences: list[EvidenceSentence]) -> Opinion | None:
        """The model's opinion, given the evidence sentences ordered closest to the claim first."""
        sentences = sentences[:MAX_SENTENCES]
        if not sentences:
            return None
        text = plain_claim(claim)
        # The title tells the model who "the co-op" or "the board" in a sentence is.
        scores = self._scores(
            tuple((f"{item.title}. {item.text}" if item.title else item.text, text) for item in sentences)
        )
        best = max(range(len(scores)), key=lambda index: scores[index][0])
        return Opinion(scores[best][0], sentences[best].evidence_id, scores[0][1], sentences[0].evidence_id)


def model_dir() -> Path:
    return Path(os.getenv("GROUNDING_MEANING_MODEL_DIR", "").strip() or DEFAULT_MODEL_DIR)


_lock = threading.Lock()
_loaded: dict[Path, MeaningModel | None] = {}


def load_meaning_model(folder: Path | None = None) -> MeaningModel | None:
    """The model, loaded once, or None (with one warning) when it cannot be used."""
    folder = folder or model_dir()
    with _lock:
        if folder not in _loaded:
            try:
                missing = [name for name in MODEL_FILES if not (folder / name).is_file()]
                if missing:
                    raise FileNotFoundError(f"{', '.join(missing)} not in {folder}; run python scripts/download_meaning_model.py")
                _loaded[folder] = MeaningModel(folder)
            except Exception as exc:
                logger.warning("meaning_check_unavailable answers are checked by the rules alone: %s", exc)
                _loaded[folder] = None
        return _loaded[folder]


def configured_meaning_check() -> MeaningModel | None:
    """The second opinion if GROUNDING_MEANING_CHECK is on and the model is installed, else None."""
    if os.getenv("GROUNDING_MEANING_CHECK", "false").strip().lower() not in {"1", "true", "yes", "on"}:
        return None
    return load_meaning_model()


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_model(folder: Path | None = None) -> Path:
    """Fetch the pinned model files that are missing or damaged, and check their SHA-256."""
    import requests

    folder = folder or model_dir()
    folder.mkdir(parents=True, exist_ok=True)
    for name, (remote, expected) in MODEL_FILES.items():
        target = folder / name
        if target.is_file() and _sha256(target) == expected:
            print(f"{name}: already there")
            continue
        partial = target.with_suffix(target.suffix + ".part")
        try:
            with requests.get(MODEL_URL + remote, stream=True, timeout=60) as response:
                response.raise_for_status()
                with partial.open("wb") as stream:
                    for block in response.iter_content(1 << 20):
                        stream.write(block)
            if _sha256(partial) != expected:
                raise RuntimeError(f"{name} does not match its published checksum; it was not installed")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
        print(f"{name}: downloaded, {target.stat().st_size / 1e6:.0f} MB")
    return folder
