"""Book profile detection (spec section 3.2).

One cheap LLM call on three samples (start, middle, end), about 3k tokens in
total, returning {profile, genre, pov, language, confidence}.
"""

from backend import llm
from backend.config import render_prompt
from backend.pipeline.tokens import count_tokens
from backend.schemas import Profile, Section

SAMPLE_TOKENS = 1000  # per sample, 3 samples = about 3k tokens


async def detect_profile(title: str, sections: list[Section]) -> Profile:
    paragraphs = [text for section in sections for text in section.paragraphs]
    start, middle, end = _samples(paragraphs)
    messages = render_prompt(
        "profile", title=title, sample_start=start, sample_middle=middle, sample_end=end
    )
    return await llm.call("profile", "cheap", messages, Profile)


def _samples(paragraphs: list[str]) -> tuple[str, str, str]:
    """Three non-overlapping samples of about SAMPLE_TOKENS each: start, middle, end."""
    start, start_end = _take(paragraphs, 0, step=1)
    end, end_start = _take(paragraphs, len(paragraphs) - 1, step=-1, floor=start_end)
    middle, _ = _take(paragraphs, (start_end + end_start) // 2, step=1, ceiling=end_start)
    return start, middle, end


def _take(
    paragraphs: list[str], index: int, step: int, floor: int = 0, ceiling: int | None = None
) -> tuple[str, int]:
    """Collect whole paragraphs from `index` in direction `step` until the token budget.

    Returns the sample text and the first index past it (in walking direction),
    so the next sample can avoid overlapping.
    """
    ceiling = len(paragraphs) if ceiling is None else ceiling
    taken: list[str] = []
    used = 0
    while floor <= index < ceiling:
        cost = count_tokens(paragraphs[index])
        if taken and used + cost > SAMPLE_TOKENS:
            break
        taken.append(paragraphs[index])
        used += cost
        index += step
    if step < 0:
        taken.reverse()
    return "\n\n".join(taken), index
