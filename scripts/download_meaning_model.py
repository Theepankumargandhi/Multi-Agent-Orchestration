"""Download the model behind GROUNDING_MEANING_CHECK (about 96 MB, from Hugging Face) into data/models."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from agent.meaning import download_model  # noqa: E402

if __name__ == "__main__":
    try:
        folder = download_model()
    except Exception as exc:
        sys.exit(f"Could not install the model: {exc}")
    print(f"Installed in {folder}. Set GROUNDING_MEANING_CHECK=true to use it.")
