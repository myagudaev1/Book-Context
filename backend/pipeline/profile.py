"""Book profile detection (spec section 3.2).

One cheap LLM call on three samples (start, middle, end), about 3k tokens in
total, returning {profile, genre, pov, language, confidence}.
"""

import re
from collections import Counter

from backend import llm
from backend.config import active_engine, render_prompt
from backend.pipeline.decisions import build_question
from backend.pipeline.tokens import count_tokens
from backend.schemas import Profile, Section

SAMPLE_TOKENS = 1000  # per sample, 3 samples = about 3k tokens


async def detect_profile(title: str, sections: list[Section], language_hint: str | None = None) -> Profile:
    paragraphs = [text for section in sections for text in section.paragraphs]
    start, middle, end = _samples(paragraphs)
    if active_engine() == "gemini_hybrid":
        try:
            return await _decide_profile(title, start, middle, end, language_hint)
        except llm.LLMError:
            llm.note_fallback("profile")  # safety block or API failure: ask Haiku instead
    messages = render_prompt(
        "profile", title=title, sample_start=start, sample_middle=middle, sample_end=end
    )
    return await llm.call("profile", "cheap", messages, Profile)


async def _decide_profile(title: str, start: str, middle: str, end: str, language_hint: str | None) -> Profile:
    """One Decision call: choice questions for profile, pov and genre. Language comes from code."""
    shared = (
        f"Book title: {title}\n\n=== Sample 1 (near the start) ===\n{start}\n\n"
        f"=== Sample 2 (middle) ===\n{middle}\n\n=== Sample 3 (near the end) ===\n{end}"
    )
    questions = [build_question("decision_profile", name, name) for name in ("profile", "pov", "genre")]
    answers = (await llm.decide("profile", shared, questions)).answers
    return Profile(
        profile=answers["profile"].top,
        genre=answers["genre"].top,
        pov=answers["pov"].top,
        language=detect_language(" ".join((start, middle, end)), language_hint),
        confidence=round(answers["profile"].top_probability, 3),
    )


# The most common function words per language. Enough to tell apart the
# languages a book upload is likely to be in; anything else falls back to the
# file's own language tag, then to English.
_STOPWORDS = {
    "en": "the and of to in that was he it his with her had for not you she as at on but",
    "de": "der die und das ist nicht ich sie den mit sich auf ein eine dem zu es war er von",
    "fr": "le la les et de des un une que qui dans est pas il elle ne se pour au ce du",
    "es": "el la los las de y que en un una no se por con su para es lo al como",
    "it": "il la di che e non un una per in con si le da era lo del gli come ma",
    "pt": "o a de que e do da em um uma para com os as se por mais como mas ao",
    "nl": "de het een en van ik dat niet in is op te zijn hij met was voor er maar",
    "ru": "и в не на что он я с как это она по но его к у же вы за бы так",
    "uk": "і в не на що він я з як це вона по але його до у же ви за й та є",
}
_STOPWORD_SETS = {language: set(words.split()) for language, words in _STOPWORDS.items()}
MIN_LANGUAGE_HITS = 20  # fewer stopword hits than this: the text is too short or in another language


def detect_language(text: str, hint: str | None = None) -> str:
    """ISO 639-1 code of the text by stopword counts; `hint` (file metadata) if unclear."""
    words = Counter(re.findall(r"[^\W\d_]+", text.lower()))
    scores = {
        language: sum(count for word, count in words.items() if word in stopwords)
        for language, stopwords in _STOPWORD_SETS.items()
    }
    best = max(scores, key=lambda language: scores[language])
    if scores[best] >= MIN_LANGUAGE_HITS:
        return best
    hint = (hint or "").strip().lower()[:2]
    return hint if len(hint) == 2 and hint.isalpha() else "en"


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
