"""One live call to the Gemini Decisions API, to see the real response shape.

Run: .venv/bin/python -m backend.scripts.decision_smoke
Uses an invented paragraph (never book text) and one question of each type.
Prints field names, probability formats and usage fields. Never prints the key.
"""

import asyncio
import json
import os
import time
from typing import Any

from dotenv import load_dotenv

from backend.config import ROOT

MODEL = "gemini-decision-1"

PARAGRAPH = (
    "Mara pushed the workshop door open and found the kiln still warm. "
    "Her brother Tobin had promised to wait, but his coat was gone and a note "
    "lay on the bench: 'Back by dusk, do not open the blue crate.' "
    "She laughed, then looked at the crate for a long time."
)

QUESTIONS: dict[str, dict[str, Any]] = {
    "yes_no": {
        "type": "noul",
        "instructions": "Is Tobin physically present in the workshop in this passage?",
    },
    "choice": {
        "type": "choice",
        "instructions": "Which emotion does a reader of this passage most likely feel?",
        "criteria": {
            "curiosity": "wanting to know what happens or what is hidden",
            "fear": "feeling afraid or threatened",
            "sadness": "feeling sorrow or loss",
            "other": "none of the other options fits",
        },
    },
    "score": {
        "type": "score",
        "instructions": "How emotionally charged is this passage?",
        "criteria": [
            "flat, routine, informational",
            "mild feeling",
            "clear emotional charge",
            "strong emotion",
            "extreme emotion",
        ],
    },
}


def _dump(obj: Any) -> Any:
    """Plain data from whatever the SDK returns."""
    for attr in ("model_dump", "to_dict", "dict"):
        if hasattr(obj, attr):
            try:
                return getattr(obj, attr)()
            except Exception:
                pass
    return obj


async def main() -> None:
    from google import genai

    load_dotenv(ROOT / ".env")
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise SystemExit("GEMINI_API_KEY is empty in .env")
    client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})

    for attempt in (1, 2):
        started = time.perf_counter()
        result = await client.aio.decisions.create(model=MODEL, input=PARAGRAPH, questions=QUESTIONS)
        print(f"call {attempt}: {time.perf_counter() - started:.3f} s")
    print("result type:", type(result).__module__, type(result).__name__)
    print(json.dumps(_dump(result), indent=2, default=str))


if __name__ == "__main__":
    asyncio.run(main())
