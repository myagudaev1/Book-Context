"""Storylines (spec section 3.8).

One strong-model call with a compact line per segment (id, position, kind,
narrative mode, summary, characters, storyline hint) returns 3 to 12
storylines and a primary plus optional secondary storyline per segment.

Code then checks: every segment assigned exactly once, keys valid, 3 to 12
storylines, none with fewer than 2 (primary) segments. If anything is wrong,
the call is retried once with the problems listed; whatever is still wrong
after that is repaired deterministically (an orphan segment joins its
neighbour's storyline, a too-small storyline folds into its segments'
secondary or neighbouring storyline). Synthetic frame segments are not sent;
they take the majority storyline of the segments inside them.

Engine gemini_hybrid (spec section 3.1): one Haiku call names the threads
(`storylines_names_v1`), one Decision call assigns every segment (a choice
among the threads plus "other"), and code enforces the same rules. If the
Decision call fails or fewer threads survive than the book needs, the Sonnet
path above runs instead.
"""

import asyncio
import json
from collections import Counter

from pydantic import BaseModel, Field

from backend import llm
from backend.config import active_engine, render_prompt, threshold
from backend.pipeline.decisions import build_question
from backend.schemas import Character, DecisionAnswer, Segment, Storyline, StorylineReply

MIN_STORYLINES, MAX_STORYLINES, MIN_SEGMENTS = 3, 12, 2
CHARACTERS_SHOWN = 6


def storyline_bounds(segment_count: int) -> tuple[int, int]:
    """3 to 12, relaxed for tiny books that cannot hold 3 storylines of 2."""
    return min(MIN_STORYLINES, max(1, segment_count // MIN_SEGMENTS)), MAX_STORYLINES


Assignments = dict[str, tuple[str, str | None]]  # segment id -> (primary key, secondary key)


async def assign_storylines(
    segments: list[Segment],
    characters: list[Character],
    title: str,
    profile: str,
    label: str,
    texts: dict[str, str] | None = None,
) -> tuple[list[Storyline], dict[str, tuple[str, str | None]]]:
    """Returns the storylines (ids st01, ...) and segment id -> (primary id, secondary id).
    With `texts` (words lazy: segment id -> its own text) the threads are named
    from evidence sentences and each segment is assigned by its text."""
    real = [s for s in segments if not s.synthetic]
    low, high = storyline_bounds(len(real))
    messages = render_prompt(
        "storylines",
        title=title,
        profile=profile,
        label=label,
        low=str(low),
        high=str(high),
        segments=segments_text(real, characters),
    )
    ids = [s.id for s in real]
    if active_engine() == "gemini_hybrid":
        try:
            if texts is not None:
                names, assignments = await decide_storylines_by_text(
                    real, characters, title, profile, label, low, high, texts
                )
            else:
                names, assignments = await decide_storylines(real, characters, title, profile, label, low, high)
        except llm.LLMError:
            llm.note_fallback("storylines")  # blocked, failed or too few threads: the Sonnet path below
        else:
            return finalize(names, assignments, segments)
    reply = await llm.call("storylines", "strong", messages, StorylineReply)
    problems = storyline_problems(reply, ids, low, high)
    if problems:
        retry = [
            *messages,
            {"role": "assistant", "content": reply.model_dump_json()},
            {
                "role": "user",
                "content": "Your answer has these problems:\n- " + "\n- ".join(problems)
                + "\nReply again with the complete corrected JSON object.",
            },
        ]
        reply = await llm.call("storylines", "strong", retry, StorylineReply)
    names, assignments = repair(reply, ids, high)
    return finalize(names, assignments, segments)


def segments_text(segments: list[Segment], characters: list[Character]) -> str:
    """One JSON line per segment. Characters are referred to by global name."""
    name_of = {c.id: c.name for c in characters}
    rows = []
    for s in segments:
        people = [
            name_of.get(getattr(c, "id", None), c.name)
            for c in sorted(s.characters, key=lambda c: c.presence != "on_scene")
        ]
        rows.append(
            {
                "id": s.id,
                "pos": round(s.position_start, 3),
                "in": s.parent_id,
                "kind": s.kind,
                "mode": s.narrative_mode,
                "summary": s.summary,
                "characters": list(dict.fromkeys(people))[:CHARACTERS_SHOWN],
                "hint": s.storyline_hint,
            }
        )
    return "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)


def storyline_problems(reply: StorylineReply, segment_ids: list[str], low: int, high: int) -> list[str]:
    problems = []
    keys = [s.key for s in reply.storylines]
    if not low <= len(keys) <= high:
        problems.append(f"There are {len(keys)} storylines; there must be {low} to {high}.")
    dupes = sorted(k for k, n in Counter(keys).items() if n > 1)
    if dupes:
        problems.append(f"Storyline keys used twice: {', '.join(dupes)}")
    known = set(segment_ids)
    seen = Counter(a.segment_id for a in reply.assignments)
    missing = [sid for sid in segment_ids if sid not in seen]
    if missing:
        problems.append(f"Segments without an assignment (assign each): {', '.join(missing[:60])}")
    unknown = sorted(sid for sid in seen if sid not in known)
    if unknown:
        problems.append(f"Unknown segment ids (use only the given ids): {', '.join(unknown[:30])}")
    twice = sorted(sid for sid, n in seen.items() if n > 1 and sid in known)
    if twice:
        problems.append(f"Segments assigned more than once: {', '.join(twice[:30])}")
    key_set = set(keys)
    bad = sorted(
        {a.primary for a in reply.assignments if a.primary not in key_set}
        | {a.secondary for a in reply.assignments if a.secondary and a.secondary not in key_set}
    )
    if bad:
        problems.append(f"Assignments use unknown storyline keys: {', '.join(bad)}")
    counts = Counter(a.primary for a in reply.assignments if a.segment_id in known)
    small = [k for k in keys if counts[k] < MIN_SEGMENTS]
    if small:
        problems.append(
            "Storylines with fewer than 2 segments as primary (merge them into another "
            f"storyline or give them more segments): {', '.join(small)}"
        )
    return problems


def repair(reply: StorylineReply, segment_ids: list[str], high: int) -> tuple[dict[str, tuple[str, str]], Assignments]:
    """Make the reply valid whatever it contains. Returns key -> (name,
    description) and a complete assignment for every segment id."""
    names: dict[str, tuple[str, str]] = {}
    for draft in reply.storylines:
        names.setdefault(draft.key, (draft.name, draft.description))
    known = set(segment_ids)
    raw: dict[str, tuple[str | None, str | None]] = {}
    for a in reply.assignments:
        if a.segment_id in known and a.segment_id not in raw:
            primary = a.primary if a.primary in names else None
            secondary = a.secondary if a.secondary in names and a.secondary != primary else None
            raw[a.segment_id] = (primary, secondary)
    if not names:
        names["S1"] = ("Main storyline", "")

    def fill(assign: dict[str, tuple[str | None, str | None]]) -> Assignments:
        """Every segment gets a primary: its secondary, else its neighbour's."""
        out: Assignments = {}
        fallback = Counter(p for p, _ in assign.values() if p).most_common(1)
        default = fallback[0][0] if fallback else next(iter(names))
        previous = None
        for sid in segment_ids:
            primary, secondary = assign.get(sid, (None, None))
            if primary is None:
                primary, secondary = secondary or previous or _next_primary(sid, segment_ids, assign) or default, None
            out[sid] = (primary, secondary if secondary != primary else None)
            previous = primary
        return out

    assigned = fill(raw)
    while True:
        counts = Counter(p for p, _ in assigned.values())
        live = [k for k in names if counts[k]]
        small = [k for k in live if counts[k] < MIN_SEGMENTS]
        too_many = len(live) > high
        if not small and not too_many:
            break
        if len(live) <= 1:
            break
        victim = min(small or live, key=lambda k: (counts[k], k))
        names_left = {k: v for k, v in names.items() if k != victim}
        names = names_left
        assigned = fill(
            {
                sid: (None if p == victim else p, None if s == victim else s)
                for sid, (p, s) in assigned.items()
            }
        )
    counts = Counter(p for p, _ in assigned.values())
    names = {k: v for k, v in names.items() if counts[k]}
    assigned = {sid: (p, s if s in names else None) for sid, (p, s) in assigned.items()}
    return names, assigned


def _next_primary(sid: str, order: list[str], assign: dict) -> str | None:
    for later in order[order.index(sid) + 1 :]:
        primary = assign.get(later, (None, None))[0]
        if primary:
            return primary
    return None


def finalize(
    names: dict[str, tuple[str, str]], assigned: Assignments, segments: list[Segment]
) -> tuple[list[Storyline], dict[str, tuple[str, str | None]]]:
    """Storyline ids by first appearance; frames take their children's majority."""
    order = [s for s in sorted(segments, key=lambda s: (s.position_start, -s.position_end))]
    first_seen: list[str] = []
    for s in order:
        if s.id in assigned and assigned[s.id][0] not in first_seen:
            first_seen.append(assigned[s.id][0])
    key_to_id = {key: f"st{n:02d}" for n, key in enumerate(first_seen, start=1)}

    result: dict[str, tuple[str, str | None]] = {
        sid: (key_to_id[p], key_to_id.get(s) if s else None) for sid, (p, s) in assigned.items()
    }
    children: dict[str, list[str]] = {}
    for s in segments:
        if s.parent_id:
            children.setdefault(s.parent_id, []).append(s.id)

    def majority(frame_id: str) -> str | None:
        votes: Counter = Counter()
        stack = list(children.get(frame_id, []))
        while stack:
            sid = stack.pop()
            if sid in result and sid in assigned:
                votes[result[sid][0]] += 1
            stack.extend(children.get(sid, []))
        return votes.most_common(1)[0][0] if votes else None

    for s in segments:
        if s.synthetic:
            primary = majority(s.id)
            if primary:
                result[s.id] = (primary, None)

    storylines = [
        Storyline(
            id=key_to_id[key],
            name=names[key][0],
            description=names[key][1],
            segment_ids=[s.id for s in order if result.get(s.id, (None,))[0] == key_to_id[key]],
        )
        for key in first_seen
    ]
    return storylines, result


# ---------- engine gemini_hybrid: Haiku names the threads, Decision assigns ----------

OTHER = "other"


class ThreadDraft(BaseModel):
    id: str
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=400)


class ThreadNames(BaseModel):
    storylines: list[ThreadDraft]


async def decide_storylines(
    real: list[Segment], characters: list[Character], title: str, profile: str, label: str, low: int, high: int
) -> tuple[dict[str, tuple[str, str]], Assignments]:
    """Returns key -> (name, description) and a complete assignment, like `repair`.
    Raises LLMError when the result cannot satisfy the rules."""
    lines = segments_text(real, characters)
    names = await name_threads(lines, title, profile, label, low, high)
    options = thread_options(names)
    threads = "\n".join(f"{key}: {text}" for key, text in options.items())
    shared = f"Book title: {title}\n\nThreads of this book:\n{threads}\n\nSegments, one JSON object per line:\n{lines}"
    questions = [
        build_question(
            "decision_storyline", "thread", f"s{n}", options=options,
            segment=s.id, position=str(round(s.position_start, 3)),  # the `pos` of the segment's line
        )
        for n, s in enumerate(real)
    ]
    answers = (await llm.decide("storylines", shared, questions)).answers
    ranked = {s.id: answers[f"s{n}"] for n, s in enumerate(real)}
    names, assigned = enforce_rules(names, ranked, [s.id for s in real])
    if len(names) < low:
        raise llm.LLMError(f"storylines: only {len(names)} threads survive, {low} needed")
    return names, assigned


def thread_options(names: dict[str, tuple[str, str]]) -> dict[str, str]:
    return {key: f"{name}: {description}".rstrip(": ") for key, (name, description) in names.items()}


async def name_threads(
    lines: str, title: str, profile: str, label: str, low: int, high: int
) -> dict[str, tuple[str, str]]:
    """One Haiku call (`storylines_names`) names the threads: key T1.. -> (name,
    description). One retry when too few; raises LLMError if still too few."""
    messages = render_prompt(
        "storylines_names", title=title, profile=profile, label=label, low=str(low), high=str(high), segments=lines
    )
    reply = await llm.call("storyline_names", "cheap", messages, ThreadNames)
    if len(reply.storylines) < low:  # one retry with the problem stated, like the Sonnet path
        retry = [
            *messages,
            {"role": "assistant", "content": reply.model_dump_json()},
            {
                "role": "user",
                "content": f"You named {len(reply.storylines)} threads; there must be {low} to {high}. "
                "Split the broadest thread by what its segments are about. Reply again with the complete JSON object.",
            },
        ]
        reply = await llm.call("storyline_names", "cheap", retry, ThreadNames)
    drafts = reply.storylines[:high]
    if len(drafts) < low:
        raise llm.LLMError(f"storylines: only {len(drafts)} threads named, {low} needed")
    return {f"T{n}": (d.name, d.description) for n, d in enumerate(drafts, start=1)}


# ---------- words lazy: threads from evidence sentences, assignment by text ----------


def evidence_text(segments: list[Segment], characters: list[Character]) -> str:
    """One JSON line per segment for naming threads without summaries: its
    evidence sentence and the people physically present."""
    name_of = {c.id: c.name for c in characters}
    rows = []
    for s in segments:
        present = [name_of.get(getattr(c, "id", None), c.name) for c in s.characters if c.presence == "on_scene"]
        rows.append(
            {
                "id": s.id,
                "pos": round(s.position_start, 3),
                "in": s.parent_id,
                "kind": s.kind,
                "mode": s.narrative_mode,
                "sentence": s.evidence_quote,
                "on_scene": list(dict.fromkeys(present))[:CHARACTERS_SHOWN],
            }
        )
    return "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)


async def decide_storylines_by_text(
    real: list[Segment],
    characters: list[Character],
    title: str,
    profile: str,
    label: str,
    low: int,
    high: int,
    texts: dict[str, str],
) -> tuple[dict[str, tuple[str, str]], Assignments]:
    """Haiku names the threads from evidence sentences and on-scene people;
    one Decision call per segment with the threads and that segment's own text
    as input assigns it. A segment whose call fails takes the answer of the
    segment before it (else after it); all failing raises LLMError."""
    names = await name_threads(evidence_text(real, characters), title, profile, label, low, high)
    options = thread_options(names)
    threads = "\n".join(f"{key}: {text}" for key, text in options.items())

    async def one(s: Segment) -> DecisionAnswer | None:
        position = str(round(s.position_start, 3))
        shared = (
            f"Book title: {title}\n\nThreads of this book:\n{threads}\n\n"
            f"The passage of segment {s.id} (at position {position} of the book):\n{texts.get(s.id, '')}"
        )
        question = build_question("decision_storyline", "thread", "s", options=options, segment=s.id, position=position)
        try:
            return (await llm.decide("storylines", shared, [question])).answers["s"]
        except llm.LLMError:
            llm.note_fallback("storylines")
            return None

    answers = await asyncio.gather(*(one(s) for s in real))
    if not any(answers):
        raise llm.LLMError("storylines: every assignment call failed")
    filled: list[DecisionAnswer] = []
    for n, answer in enumerate(answers):
        if answer is None:
            answer = filled[-1] if filled else next(a for a in answers[n + 1 :] if a is not None)
        filled.append(answer)
    ranked = {s.id: answer for s, answer in zip(real, filled)}
    names, assigned = enforce_rules(names, ranked, [s.id for s in real])
    if len(names) < low:
        raise llm.LLMError(f"storylines: only {len(names)} threads survive, {low} needed")
    return names, assigned


def enforce_rules(
    names: dict[str, tuple[str, str]], answers: dict[str, DecisionAnswer], segment_ids: list[str]
) -> tuple[dict[str, tuple[str, str]], Assignments]:
    """Every segment gets its most probable real thread ("other" never wins).
    Threads with fewer than 2 segments are dropped, smallest first, and their
    segments move to their next best surviving thread. The secondary is the
    next surviving thread when its probability is above the threshold."""
    cutoff = threshold("secondary")
    order = {sid: [(k, p) for k, p in answers[sid].ranked() if k != OTHER] for sid in segment_ids}
    live = set(names)

    def assign() -> Assignments:
        out: Assignments = {}
        for sid in segment_ids:
            best = [(k, p) for k, p in order[sid] if k in live]
            secondary = best[1][0] if len(best) > 1 and best[1][1] > cutoff else None
            out[sid] = (best[0][0], secondary)
        return out

    while True:
        assigned = assign()
        counts = Counter(primary for primary, _ in assigned.values())
        small = [k for k in live if counts[k] < MIN_SEGMENTS]
        if not small or len(live) <= 1:
            break
        live.discard(min(small, key=lambda k: (counts[k], k)))
    used = {primary for primary, _ in assigned.values()}
    return {k: v for k, v in names.items() if k in used}, assigned


def storyline_stretches(segments: list[Segment]) -> dict[str, int]:
    """Storyline id -> number of separate stretches of real segments in
    reading order. A book cut into one thread per act shows 1 everywhere
    (the "staircase"); threads that weave through the book show more."""
    real = sorted((s for s in segments if not s.synthetic), key=lambda s: (s.position_start, -s.position_end))
    stretches: Counter = Counter()
    previous = None
    for s in real:
        current = getattr(s, "storyline_id", None)
        if current and current != previous:
            stretches[current] += 1
        previous = current
    return dict(sorted(stretches.items()))
