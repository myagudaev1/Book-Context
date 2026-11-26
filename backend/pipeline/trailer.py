"""30-second trailer (spec section 6).

Selection happens in code, not by the model:
- Fiction, memoir, play, collection: segments that end in the last 15% of
  the book are never used (no spoilers). From the rest, preferring
  narrative_mode `scene`, mostly from the largest storyline plus one other:
  1 calm establishing segment, 2 to 3 rising segments, the 1 to 2 most
  intense segments, then make sure the 3 most frequent characters appear.
- Expository: the most intense anecdote as the hook, the central idea or
  conflict, and 2 to 3 key lessons, from the whole book.

One strong-model call writes the script from meta, profile, main characters,
storylines and the selected segments (summary, scores, quote), never the full
text. Code checks 6 to 10 shots, 70 to 80 voiceover words, 0 to 30 s covered
without gaps, and that every shot's source is a selected segment; one
regeneration with the problems listed if a check fails. The attempt with fewer
failing checks is kept (the regeneration on a tie) and whatever still fails is
recorded in `trailer.warnings`: a trailer never fails the book. A shot citing
an unselected segment loses the citation so no shot can point into the
spoiler zone.

Engine gemini_hybrid adds two Decision guards (spec section 3.1). Before
writing, fiction only: candidates that reveal a twist, a death or the ending
are dropped and the selection logic picks the next ones. After writing: the
script must not reveal the ending and every shot's visual must match its
source segment; a failed check joins the problems list above.
"""

import json
from collections import Counter

from backend import llm
from backend.config import active_engine, prompt_blocks, render_prompt, threshold
from backend.pipeline.decisions import build_question
from backend.schemas import (
    BookMeta,
    BookProfile,
    BookSegment,
    Character,
    Storyline,
    Trailer,
    TrailerScript,
)

FICTION_PROFILES = {"narrative_fiction", "memoir", "play", "collection"}
SPOILER_CUTOFF = 0.85  # fiction: segments must end before this point of the book
ESTABLISHING_ZONE = 0.33  # the calm opener comes from the first third
MIN_SCENES = 5  # prefer narrative_mode scene when at least this many qualify
MAX_SELECTED = 8
TOP_CHARACTERS = 3
SHOTS = (6, 10)
VOICEOVER_WORDS = (70, 80)
DURATION = 30.0
TOLERANCE = 0.05  # seconds

Pick = tuple[BookSegment, str]  # (segment, role)


# ---------- selection ----------


def select_segments(
    profile: str,
    segments: list[BookSegment],
    characters: list[Character],
    storylines: list[Storyline],
    exclude: set[str] | None = None,
) -> list[Pick]:
    """`exclude`: segment ids that must not be picked (spoilers found by the guard)."""
    real = [s for s in segments if not s.synthetic and s.id not in (exclude or ())]
    if not real:
        return []
    if profile in FICTION_PROFILES:
        return _select_fiction(real, characters, storylines)
    return _select_expository(real, storylines)


def _storyline_rank(segments: list[BookSegment], storylines: list[Storyline]) -> list[str]:
    counts = Counter(s.storyline_id for s in segments if s.storyline_id)
    order = {st.id: n for n, st in enumerate(storylines)}
    return sorted(counts, key=lambda sid: (-counts[sid], order.get(sid, 99)))


def _in(segment: BookSegment, storyline_id: str | None) -> bool:
    return storyline_id is not None and storyline_id in (
        segment.storyline_id, segment.secondary_storyline_id
    )


def _select_fiction(
    real: list[BookSegment], characters: list[Character], storylines: list[Storyline]
) -> list[Pick]:
    pool = [s for s in real if s.position_end <= SPOILER_CUTOFF]
    if not pool:
        return []
    scenes = [s for s in pool if s.narrative_mode == "scene"]
    preferred = scenes if len(scenes) >= MIN_SCENES else pool
    ranked = _storyline_rank(real, storylines)
    main = ranked[0] if ranked else None
    other = ranked[1] if len(ranked) > 1 else None
    eligible = [s for s in preferred if _in(s, main) or _in(s, other)]
    if len(eligible) < 4:
        eligible = preferred

    chosen: dict[str, Pick] = {}

    def add(segment: BookSegment, role: str) -> None:
        chosen.setdefault(segment.id, (segment, role))

    def free(items: list[BookSegment]) -> list[BookSegment]:
        return [s for s in items if s.id not in chosen]

    # 1 calm establishing segment, early, from the main storyline if possible.
    early = [s for s in eligible if s.position_start < ESTABLISHING_ZONE] or eligible[: max(1, len(eligible) // 3)]
    opener = min(early, key=lambda s: (s.emotional_level.intensity, not _in(s, main), s.position_start))
    add(opener, "establishing")

    # 1 to 2 peaks: the most intense, main storyline first on ties, later first.
    def peak_key(s: BookSegment):
        return (-s.emotional_level.intensity, not _in(s, main), -s.position_start)

    later = [s for s in free(eligible) if s.position_start > opener.position_start] or free(eligible)
    peaks = sorted(later, key=peak_key)[: 2 if len(pool) >= 6 else 1]
    for segment in peaks:
        add(segment, "peak")

    # 2 to 3 rising segments between the opener and the first peak, spread out.
    if peaks:
        first_peak = min(p.position_start for p in peaks)
        top = max(p.emotional_level.intensity for p in peaks)
        between = [
            s for s in free(eligible)
            if opener.position_start < s.position_start < first_peak
            and opener.emotional_level.intensity < s.emotional_level.intensity <= top
        ]
        if len(between) < 2:
            between = [s for s in free(eligible) if opener.position_start < s.position_start < first_peak]
        if len(between) < 2:
            between = sorted(free(eligible), key=peak_key)[:3]
        for segment in _spread(sorted(between, key=lambda s: s.position_start), 3):
            add(segment, "rising")

    # One other storyline must be represented.
    if other and not any(_in(s, other) for s, _ in chosen.values()):
        candidates = sorted(free([s for s in preferred if _in(s, other)]), key=peak_key)
        if candidates:
            rising = [s for s, role in chosen.values() if role == "rising"]
            if len(rising) >= 3:
                weakest = min(rising, key=lambda s: s.emotional_level.intensity)
                del chosen[weakest.id]
            add(candidates[0], "rising")

    # The most frequent characters must appear on scene.
    for character in _top_characters(characters):
        if any(_on_scene(s, character.id) for s, _ in chosen.values()):
            continue
        if len(chosen) >= MAX_SELECTED:
            break
        with_them = sorted(free([s for s in preferred if _on_scene(s, character.id)]), key=peak_key)
        with_them = with_them or sorted(free([s for s in pool if _on_scene(s, character.id)]), key=peak_key)
        if with_them:
            add(with_them[0], "rising")

    return sorted(chosen.values(), key=lambda pick: pick[0].position_start)


def _select_expository(real: list[BookSegment], storylines: list[Storyline]) -> list[Pick]:
    chosen: dict[str, Pick] = {}

    def best(items: list[BookSegment]) -> BookSegment | None:
        items = [s for s in items if s.id not in chosen]
        return max(items, key=lambda s: (s.emotional_level.intensity, -s.position_start), default=None)

    hook = best([s for s in real if s.kind == "anecdote"]) or best(real)
    chosen[hook.id] = (hook, "hook")
    ranked = _storyline_rank(real, storylines)
    main = ranked[0] if ranked else None
    central = (
        best([s for s in real if s.kind == "argument" and _in(s, main)])
        or best([s for s in real if s.kind == "argument"])
        or best([s for s in real if _in(s, main)])
        or best(real)
    )
    if central:
        chosen[central.id] = (central, "central idea")

    lessons = [s for s in real if s.kind == "lesson"]
    if len([s for s in lessons if s.id not in chosen]) < 2:
        lessons += [s for s in real if s.kind in ("argument", "example")]
    used_storylines: set[str | None] = set()
    for segment in sorted(lessons, key=lambda s: (-s.emotional_level.intensity, s.position_start)):
        count = sum(1 for _, role in chosen.values() if role == "key lesson")
        if count >= 3:
            break
        if segment.id in chosen or (segment.storyline_id in used_storylines and count >= 2):
            continue
        chosen[segment.id] = (segment, "key lesson")
        used_storylines.add(segment.storyline_id)
    order = {"hook": 0, "central idea": 1, "key lesson": 2}
    return sorted(chosen.values(), key=lambda pick: (order[pick[1]], pick[0].position_start))


def _spread(items: list, k: int) -> list:
    if len(items) <= k:
        return items
    step = (len(items) - 1) / (k - 1)
    return [items[round(i * step)] for i in range(k)]


def _top_characters(characters: list[Character]) -> list[Character]:
    people = [c for c in characters if c.type != "group"]
    return sorted(people, key=lambda c: -c.segment_count)[:TOP_CHARACTERS]


def _on_scene(segment: BookSegment, character_id: str) -> bool:
    return any(c.id == character_id and c.presence == "on_scene" for c in segment.characters)


# ---------- generation ----------


async def make_trailer(
    meta: BookMeta,
    profile: BookProfile,
    characters: list[Character],
    storylines: list[Storyline],
    segments: list[BookSegment],
    texts: dict[str, str] | None = None,
) -> Trailer:
    """`texts` (words lazy: segment id -> its text, at most 300 words, cut at a
    sentence end) replaces titles and summaries everywhere: the writer and the
    guards then see the selected segments' own text and nothing else of the book."""
    hybrid = active_engine() == "gemini_hybrid"
    fiction = profile.profile in FICTION_PROFILES
    if hybrid and fiction:
        picks = await select_without_spoilers(profile.profile, segments, characters, storylines, texts)
    else:
        picks = select_segments(profile.profile, segments, characters, storylines)
    selected = [s.id for s, _ in picks]
    by_id = {s.id: s for s, _ in picks}
    structure = "fiction" if fiction else "expository"

    async def check(candidate: TrailerScript) -> list[str]:
        found = trailer_problems(candidate, selected, author_known=bool(meta.author))
        if hybrid:
            found += await script_guard_problems(candidate, by_id, fiction, texts)
        return found

    messages = render_prompt(
        "trailer",
        book=book_line(meta),
        profile=profile.profile,
        genre=profile.genre,
        structure=prompt_blocks("trailer")[structure],
        characters=_characters_text(characters),
        storylines="\n".join(
            f"- {st.name} ({len(st.segment_ids)} segments): {st.description}" for st in storylines
        ),
        segments=_picks_text(picks, characters, texts),
    )
    script = await llm.call("trailer", "strong", messages, TrailerScript)
    problems = await check(script)
    if problems:
        retry = [
            *messages,
            {"role": "assistant", "content": script.model_dump_json()},
            {
                "role": "user",
                "content": "The script fails these checks:\n- " + "\n- ".join(problems)
                + "\nWrite the whole script again so it passes every check. Reply with JSON only.",
            },
        ]
        second = await llm.call("trailer", "strong", retry, TrailerScript)
        second_problems = await check(second)
        if len(second_problems) <= len(problems):
            script, problems = second, second_problems
    shots = [
        shot if shot.source_segment_id in (None, *selected) else shot.model_copy(update={"source_segment_id": None})
        for shot in script.shots
    ]
    return Trailer(logline=script.logline, shots=shots, selected_segment_ids=selected, warnings=problems)


def book_line(meta: BookMeta) -> str:
    """The prompt's "Book:" line. With an unknown author the author is left
    out entirely, so it can never reach the title card as "Author unknown"."""
    if meta.author:
        return f"{meta.title} by {meta.author}"
    return (
        f"{meta.title} (the author is not given: the title card shows the title only, "
        "and no shot mentions an author)"
    )


UNKNOWN_AUTHOR_WORDS = ("author", "unknown")  # checked in on-screen text only


def trailer_problems(
    script: TrailerScript, selected_ids: list[str], author_known: bool = True
) -> list[str]:
    problems = []
    shots = script.shots
    low, high = SHOTS
    if not low <= len(shots) <= high:
        problems.append(f"{len(shots)} shots; there must be {low} to {high}.")
    words = voiceover_words(script)
    if not VOICEOVER_WORDS[0] <= words <= VOICEOVER_WORDS[1]:
        problems.append(
            f"The voiceover has {words} words in total; it must have "
            f"{VOICEOVER_WORDS[0]} to {VOICEOVER_WORDS[1]}."
        )
    if shots:
        if abs(shots[0].timecode_start) > TOLERANCE:
            problems.append(f"The first shot starts at {shots[0].timecode_start}s, not 0s.")
        if abs(shots[-1].timecode_end - DURATION) > TOLERANCE:
            problems.append(f"The last shot ends at {shots[-1].timecode_end}s, not 30s.")
        for n, shot in enumerate(shots, start=1):
            if shot.timecode_end <= shot.timecode_start:
                problems.append(f"Shot {n} ends before it starts.")
        for n, (a, b) in enumerate(zip(shots, shots[1:]), start=1):
            if abs(b.timecode_start - a.timecode_end) > TOLERANCE:
                problems.append(
                    f"Gap or overlap between shot {n} (ends {a.timecode_end}s) and "
                    f"shot {n + 1} (starts {b.timecode_start}s)."
                )
    if not author_known:
        named = [
            n for n, shot in enumerate(shots, start=1)
            if any(w in shot.on_screen_text.lower() for w in UNKNOWN_AUTHOR_WORDS)
        ]
        if named:
            problems.append(
                "The author is not known, so on-screen text must not mention an author; remove it from "
                f"shot(s) {', '.join(map(str, named))} (the title card shows the title only)."
            )
    allowed = set(selected_ids)
    bad = [s.source_segment_id for s in shots if s.source_segment_id and s.source_segment_id not in allowed]
    if bad:
        problems.append(
            f"Shots cite segments that were not given: {', '.join(bad)}. Use only the given segment ids, or null."
        )
    return problems


def voiceover_words(script: TrailerScript) -> int:
    return sum(len(shot.voiceover.split()) for shot in script.shots)


def _characters_text(characters: list[Character]) -> str:
    top = [c for c in characters][:8]
    return "\n".join(f"- {c.name} ({c.type}): {c.description}".rstrip(": ") for c in top)


def _picks_text(picks: list[Pick], characters: list[Character], texts: dict[str, str] | None = None) -> str:
    name_of = {c.id: c.name for c in characters}
    rows = []
    for segment, role in picks:
        level = segment.emotional_level
        words = (
            {"text": texts.get(segment.id, "")}
            if texts is not None
            else {"title": segment.title, "summary": segment.summary}
        )
        rows.append(
            {
                "id": segment.id,
                "role": role,
                "position": round(segment.position_start, 2),
                **words,
                "kind": segment.kind,
                "location": segment.location,
                "people_on_scene": [
                    name_of.get(c.id, c.name) for c in segment.characters if c.presence == "on_scene"
                ],
                "intensity": level.intensity,
                "valence": level.valence,
                "dominant_emotion": level.dominant_emotion,
                "reader_feeling": segment.reader_feeling.primary,
                "quote": segment.evidence_quote,
            }
        )
    return "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)


# ---------- engine gemini_hybrid: Decision guards ----------

GUARD_ROUNDS = 3  # selection passes; each asks only about candidates not yet checked
MIN_PICKS = 4  # never let the spoiler guard shrink the selection below this


async def select_without_spoilers(
    profile: str,
    segments: list[BookSegment],
    characters: list[Character],
    storylines: list[Storyline],
    texts: dict[str, str] | None = None,
) -> list[Pick]:
    """Selection, then one Decision call over the candidates: those that reveal
    a twist, a death or the ending are excluded and the selection logic runs
    again to take the next ones (which are checked too, up to GUARD_ROUNDS).
    If the guard cannot run, the plain selection is used."""
    excluded: set[str] = set()
    cleared: set[str] = set()
    picks = select_segments(profile, segments, characters, storylines)
    for _ in range(GUARD_ROUNDS):
        unchecked = [s for s, _ in picks if s.id not in cleared]
        if not unchecked:
            break
        shared = "Candidate passages for a book trailer, one JSON object per line:\n" + "\n".join(
            json.dumps(
                {"id": s.id, "position": _percent(s), "text": texts.get(s.id, ""), "quote": s.evidence_quote}
                if texts is not None
                else {"id": s.id, "position": _percent(s), "title": s.title, "summary": s.summary, "quote": s.evidence_quote},
                ensure_ascii=False,
            )
            for s in unchecked
        )
        questions = [
            build_question("decision_trailer", "spoiler", f"c{n}", segment=s.id, position=_percent(s))
            for n, s in enumerate(unchecked)
        ]
        try:
            answers = (await llm.decide("trailer_guard", shared, questions)).answers
        except llm.LLMError:
            llm.note_fallback("trailer_guard")
            break
        spoilers = {s.id for n, s in enumerate(unchecked) if answers[f"c{n}"].p_yes > threshold("spoiler")}
        cleared |= {s.id for s in unchecked} - spoilers
        if not spoilers:
            break
        excluded |= spoilers
        again = select_segments(profile, segments, characters, storylines, exclude=excluded)
        if len(again) < MIN_PICKS:  # too little left: keep what is known to be clean, if enough
            clean = [pick for pick in picks if pick[0].id not in excluded]
            return clean if len(clean) >= MIN_PICKS else picks
        picks = again
    return [pick for pick in picks if pick[0].id not in excluded] or picks


def _percent(segment: BookSegment) -> str:
    return f"{round(segment.position_start * 100)}%"


def script_text(script: TrailerScript) -> str:
    lines = [f"Trailer logline: {script.logline}"]
    for n, shot in enumerate(script.shots, start=1):
        lines.append(
            f"Shot {n} ({shot.timecode_start:g}s to {shot.timecode_end:g}s). Visual: {shot.visual} "
            f"Voiceover: {shot.voiceover or 'none'} On-screen text: {shot.on_screen_text or 'none'}"
        )
    return "\n".join(lines)


async def script_guard_problems(
    script: TrailerScript, selected: dict[str, BookSegment], fiction: bool, texts: dict[str, str] | None = None
) -> list[str]:
    """One Decision call on the written script. Returns problems in the
    wording the regeneration prompt uses; none if the guard cannot run.
    With `texts` the cited passages' text follows the script in the input
    and each shot is compared with it (not with a summary)."""
    questions = []
    cited: list[str] = []
    if fiction:
        questions.append(build_question("decision_trailer", "reveals_ending", "ending"))
    for n, shot in enumerate(script.shots, start=1):
        source = selected.get(shot.source_segment_id or "")
        if source is None:
            continue
        if texts is not None:
            questions.append(build_question("decision_trailer", "shot_matches", f"shot{n}", shot=str(n), segment=source.id))
            if source.id not in cited:
                cited.append(source.id)
        else:
            questions.append(
                build_question("decision_trailer", "shot_matches", f"shot{n}", shot=str(n), summary=source.summary)
            )
    if not questions:
        return []
    shared = script_text(script)
    if cited:
        shared += "\n\nThe passages the shots cite:\n" + "\n".join(
            f"Passage {sid}: {(texts or {}).get(sid, '')}" for sid in cited
        )
    try:
        answers = (await llm.decide("trailer_check", shared, questions)).answers
    except llm.LLMError:
        llm.note_fallback("trailer_check")
        return []
    problems = []
    cutoff = threshold("spoiler")
    if "ending" in answers and answers["ending"].p_yes > cutoff:
        problems.append("The script reveals how the story ends; a trailer must not. Remove the ending.")
    for n, shot in enumerate(script.shots, start=1):
        answer = answers.get(f"shot{n}")
        if answer is not None and answer.p_yes < 0.5:
            problems.append(
                f"Shot {n}'s visual does not match its source segment {shot.source_segment_id}; "
                + ("show what that segment's text describes." if texts is not None else "show what that segment's summary describes.")
            )
    return problems
