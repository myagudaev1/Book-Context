"""The decision segmenter (engine gemini_hybrid, segmenter decision; Phase B).

Gemini Decision answers closed questions about where contexts may change and
how they nest; `context_builder` turns the answers into contexts. Three passes:

1. windows of about `window_tokens` of text, each owning a block of sentences
   and showing `context_tokens` before and after it: per sentence, "does a new
   context start here, and what changes?" and "is this a different narrator?";
2. groups of draft contexts: "are these two drafts one context?" and "does
   this draft hold more than one?", at most `pass2_rounds` rounds;
3. groups of final contexts: "how does this context relate to the one before
   it?" and "what kind of passage is it?", then "which earlier context does it
   return to?" for passages that may return.

All windows and groups of one pass run in parallel. Every probability is kept
in a `ContextRun` so thresholds can be tuned offline without new calls. No
book text is logged; the text goes only into the Decision calls.
"""

import asyncio
import time
from dataclasses import dataclass, field

from backend import llm
from backend.config import decision_templates, load_config
from backend.pipeline import context_builder as cb
from backend.pipeline.decisions import build_question
from backend.pipeline.sentences import render_range
from backend.pipeline.tokens import count_tokens
from backend.schemas import DecisionQuestion, NumberedBook, ProfileName

PROMPT = "decision_contexts"
BACK_EXCERPT_SENTENCES = 2  # first and last sentences shown for each context a passage may return to


@dataclass
class Sentences:
    """The book's sentences in reading order, with word and token counts."""

    ids: list[str]
    words: list[int]
    tokens: list[int]  # of the rendered line, plus the paragraph marker before it
    paragraph_start: list[bool]

    @classmethod
    def of(cls, book: NumberedBook) -> "Sentences":
        ids, words, tokens, starts = [], [], [], []
        for paragraph in book.paragraphs:
            marker = count_tokens(paragraph.marker + "\n") + 1 if paragraph.marker else 1
            for k, sentence in enumerate(paragraph.sentences):
                ids.append(sentence.id)
                words.append(len(sentence.text.split()))
                tokens.append(count_tokens(f"[{sentence.id}] {sentence.text}\n") + (marker if k == 0 else 0))
                starts.append(k == 0)
        return cls(ids, words, tokens, starts)


@dataclass
class Window:
    index: int
    owned: cb.Range
    before: cb.Range | None
    after: cb.Range | None


def make_windows(sents: Sentences, window_tokens: int, context_tokens: int) -> list[Window]:
    """Consecutive blocks of about `window_tokens`, cut between paragraphs when
    a paragraph fits, else between sentences. Every sentence is owned by
    exactly one window; each window also shows about `context_tokens` of text
    on both sides, read-only."""
    n = len(sents.ids)
    owned: list[cb.Range] = []
    start, used = 0, 0
    for i in range(n):
        if i > start and used + sents.tokens[i] > window_tokens:
            # Prefer the last paragraph start in the window, if it keeps the window at least half full.
            cut = next(
                (j for j in range(i, start, -1) if sents.paragraph_start[j] and sum(sents.tokens[start:j]) >= window_tokens // 2),
                i,
            )
            owned.append((start, cut - 1))
            start, used = cut, sum(sents.tokens[cut:i])
        used += sents.tokens[i]
    if n:
        owned.append((start, n - 1))

    def reach(from_index: int, step: int) -> cb.Range | None:
        total, j = 0, from_index
        while 0 <= j < n and total + sents.tokens[j] <= context_tokens:
            total += sents.tokens[j]
            j += step
        last = j - step
        if (step < 0 and last > from_index) or (step > 0 and last < from_index):
            return None
        return (last, from_index) if step < 0 else (from_index, last)

    return [
        Window(k, rng, reach(rng[0] - 1, -1) if rng[0] > 0 else None, reach(rng[1] + 1, 1) if rng[1] < n - 1 else None)
        for k, rng in enumerate(owned, start=1)
    ]


def text(book: NumberedBook, sents: Sentences, rng: cb.Range) -> str:
    return render_range(book, sents.ids[rng[0]], sents.ids[rng[1]])


@dataclass
class PassStats:
    calls: int = 0
    questions: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    seconds: float = 0.0

    def add(self, result, questions: int) -> None:
        self.calls += result.calls
        self.questions += questions
        self.tokens += result.input_tokens
        self.cost_usd += result.cost_usd


@dataclass
class ContextRun:
    """Everything the segmenter asked and decided, for the cache and offline tuning."""

    n: int
    windows: list[dict] = field(default_factory=list)
    change: list[dict[str, float]] = field(default_factory=list)  # pass 1, per sentence (index 0 empty)
    voice: list[float] = field(default_factory=list)
    pass2: list[dict] = field(default_factory=list)  # per round: drafts, same, split, events
    merge_small: list[dict] = field(default_factory=list)
    contexts: list[cb.Range] = field(default_factory=list)
    nest: list[dict[str, float]] = field(default_factory=list)
    kind: list[dict[str, float]] = field(default_factory=list)
    back: dict[int, dict[str, float]] = field(default_factory=dict)
    tree: cb.Tree | None = None
    stats: dict[str, PassStats] = field(default_factory=dict)
    blocked_windows: list[int] = field(default_factory=list)

    def p_change(self) -> list[float]:
        return [cb.change_probability(p) if i else 1.0 for i, p in enumerate(self.change)]


def _profile_words(profile: ProfileName) -> tuple[str, str]:
    action = str(decision_templates(PROMPT)["action_by_profile"][profile])
    change = "a new idea, argument, example or anecdote" if profile == "expository" else "action"
    return action, change


# ---------- pass 1 ----------


async def pass1(book: NumberedBook, sents: Sentences, title: str, profile: ProfileName, run: ContextRun) -> None:
    cfg = load_config().segmenter_settings
    windows = make_windows(sents, cfg.window_tokens, cfg.context_tokens)
    action, _ = _profile_words(profile)
    stats = run.stats.setdefault("pass1", PassStats())
    run.change = [{} for _ in range(len(sents.ids))]
    run.voice = [0.0] * len(sents.ids)

    async def one(window: Window) -> None:
        a, b = window.owned
        parts = [f"Book title: {title}", INPUT_NOTE]
        if window.before:
            parts.append("=== Text before (for context only) ===\n" + text(book, sents, window.before))
        parts.append("=== Text to judge ===\n" + text(book, sents, window.owned))
        if window.after:
            parts.append("=== Text after (for context only) ===\n" + text(book, sents, window.after))
        questions: list[DecisionQuestion] = []
        for i in range(max(a, 1), b + 1):
            cur, prev = sents.ids[i], sents.ids[i - 1]
            questions.append(build_question(PROMPT, "change", f"c{i}", cur=cur, prev=prev, action=action))
            questions.append(build_question(PROMPT, "voice", f"v{i}", cur=cur, prev=prev))
        if not questions:
            return
        try:
            result = await llm.decide("seg_pass1", "\n\n".join(parts), questions)
        except llm.DecisionBlocked:
            run.blocked_windows.append(window.index)
            llm.note_fallback("seg_pass1")
            return
        stats.add(result, len(questions))
        for i in range(max(a, 1), b + 1):
            run.change[i] = {k: round(v, 4) for k, v in result.answers[f"c{i}"].probabilities.items()}
            run.voice[i] = round(result.answers[f"v{i}"].p_yes, 4)

    started = time.perf_counter()
    await asyncio.gather(*(one(w) for w in windows))
    stats.seconds = round(time.perf_counter() - started, 2)
    run.windows = [{"index": w.index, "owned": list(w.owned)} for w in windows]


INPUT_NOTE = (
    "Each sentence is prefixed with its ID in brackets. Lines such as <<CHAPTER ...>> "
    "and <<BREAK>> are markers, not sentences; paragraphs and chapters are only hints."
)


# ---------- pass 2 ----------


def groups(ranges: list[cb.Range], sents: Sentences, budget: int) -> list[list[int]]:
    """Consecutive indexes into `ranges` of about `budget` tokens each. Each
    group repeats the last item of the group before it, so every neighbouring
    pair appears together in one group."""
    out: list[list[int]] = []
    current: list[int] = []
    used = 0
    for k, (a, b) in enumerate(ranges):
        size = sum(sents.tokens[a : b + 1])
        if current and used + size > budget:
            out.append(current)
            current, used = [current[-1]], sum(sents.tokens[ranges[current[-1]][0] : ranges[current[-1]][1] + 1])
        current.append(k)
        used += size
    if current and (not out or current != out[-1][-1:]):
        out.append(current)
    return out


async def pass2_round(
    book: NumberedBook,
    sents: Sentences,
    title: str,
    profile: ProfileName,
    drafts: list[cb.Range],
    ask_pairs: set[int],
    ask_split: set[int],
    run: ContextRun,
) -> tuple[dict[int, float], dict[int, float]]:
    cfg = load_config().segmenter_settings
    action, action_change = _profile_words(profile)
    stats = run.stats.setdefault("pass2", PassStats())
    same: dict[int, float] = {}
    split: dict[int, float] = {}
    asked_pairs: set[int] = set()
    asked_split: set[int] = set()

    async def one(group: list[int]) -> None:
        questions = []
        for k in group:
            if k in ask_split and k not in asked_split:
                asked_split.add(k)
                questions.append(build_question(PROMPT, "split", f"s{k}", a=f"D{k + 1}", action_change=action_change))
            if k + 1 in group and k in ask_pairs and k not in asked_pairs:
                asked_pairs.add(k)
                questions.append(build_question(PROMPT, "same", f"j{k}", a=f"D{k + 1}", b=f"D{k + 2}", action=action))
        if not questions:
            return
        shared = "\n\n".join(
            [f"Book title: {title}", INPUT_NOTE]
            + [
                f"=== Draft D{k + 1} (sentences {sents.ids[drafts[k][0]]} to {sents.ids[drafts[k][1]]}) ===\n"
                + text(book, sents, drafts[k])
                for k in group
            ]
        )
        result = await llm.decide("seg_pass2", shared, questions)
        stats.add(result, len(questions))
        for q in questions:
            k = int(q.key[1:])
            (split if q.key[0] == "s" else same)[k] = round(result.answers[q.key].p_yes, 4)

    # Questions are assigned to groups before the calls start, so no question is asked twice.
    plan = groups(drafts, sents, cfg.group_tokens)
    await asyncio.gather(*(one(g) for g in plan))
    return same, split


# ---------- pass 3 ----------


async def pass3(
    book: NumberedBook, sents: Sentences, title: str, profile: ProfileName, contexts: list[cb.Range], run: ContextRun
) -> None:
    cfg = load_config().segmenter_settings
    templates = decision_templates(PROMPT)
    kinds = list(templates["kinds_by_profile"][profile])
    stats = run.stats.setdefault("pass3", PassStats())
    run.nest = [{} for _ in contexts]
    run.kind = [{} for _ in contexts]
    label = [f"C{k + 1}" for k in range(len(contexts))]

    def block(k: int) -> str:
        a, b = contexts[k]
        return f"=== Context {label[k]} (sentences {sents.ids[a]} to {sents.ids[b]}) ===\n" + text(book, sents, contexts[k])

    async def one(owned: list[int]) -> None:
        questions = []
        for k in owned:
            questions.append(build_question(PROMPT, "kind", f"k{k}", only=kinds, c=label[k]))
            if k > 0:
                questions.append(build_question(PROMPT, "nest", f"n{k}", c=label[k], prev=label[k - 1]))
        shown = ([owned[0] - 1] if owned[0] > 0 else []) + owned  # the context before, for `nest`
        shared = "\n\n".join([f"Book title: {title}", INPUT_NOTE] + [block(k) for k in shown])
        result = await llm.decide("seg_pass3", shared, questions)
        stats.add(result, len(questions))
        for k in owned:
            run.kind[k] = {o: round(p, 4) for o, p in result.answers[f"k{k}"].probabilities.items()}
            if k > 0:
                run.nest[k] = {o: round(p, 4) for o, p in result.answers[f"n{k}"].probabilities.items()}

    started = time.perf_counter()
    plan = groups(contexts, sents, cfg.group_tokens)
    # Mark ownership up front: a context repeated at the start of a group belongs to the group before.
    owners: dict[int, int] = {}
    for g, group in enumerate(plan):
        for k in group:
            owners.setdefault(k, g)
    owned_by = [[k for k in group if owners[k] == g] for g, group in enumerate(plan)]
    await asyncio.gather(*(one(owned) for owned in owned_by if owned))
    stats.seconds = round(time.perf_counter() - started, 2)


async def ask_back(
    book: NumberedBook, sents: Sentences, title: str, contexts: list[cb.Range], options: dict[int, list[int]], run: ContextRun
) -> None:
    """For each passage that may return to an earlier context, one choice among
    the contexts still open at that point (from a first tree), plus "other"."""
    if not options:
        return
    stats = run.stats.setdefault("pass3", PassStats())

    def excerpt(k: int, head: bool = True, tail: bool = True) -> str:
        a, b = contexts[k]
        parts = []
        if head:
            parts.append(text(book, sents, (a, min(b, a + BACK_EXCERPT_SENTENCES - 1))))
        if tail and b - a >= BACK_EXCERPT_SENTENCES:
            parts.append("[...]\n" + text(book, sents, (max(a, b - BACK_EXCERPT_SENTENCES + 1), b)))
        return "\n".join(parts)

    shown = sorted({k for i, opts in options.items() for k in (i, *opts)})
    shared = "\n\n".join(
        [f"Book title: {title}", "The opening and closing sentences of some contexts of the book, in reading order."]
        + [f"=== Context C{k + 1} ===\n{excerpt(k, tail=k not in options)}" for k in shown]
    )
    questions = [
        build_question(PROMPT, "back", f"b{i}", options={f"C{k + 1}": "" for k in opts}, c=f"C{i + 1}")
        for i, opts in options.items()
        if opts
    ]
    if not questions:
        return
    result = await llm.decide("seg_pass3", shared, questions)
    stats.add(result, len(questions))
    for q in questions:
        run.back[int(q.key[1:])] = {o: round(p, 4) for o, p in result.answers[q.key].probabilities.items()}


def back_targets(run: ContextRun) -> dict[int, int | None]:
    out: dict[int, int | None] = {}
    for i, probs in run.back.items():
        best = max(sorted(probs), key=lambda o: probs[o])
        out[i] = None if best == "other" else int(best[1:]) - 1
    return out


# ---------- the whole segmenter ----------


async def segment(book: NumberedBook, title: str, profile: ProfileName) -> ContextRun:
    cfg = load_config().segmenter_settings
    th = cfg.thresholds
    sents = Sentences.of(book)
    run = ContextRun(n=len(sents.ids))
    await pass1(book, sents, title, profile, run)
    p_change = run.p_change()

    drafts = cb.drafts_from_cuts(run.n, cb.cuts_from_pass1(p_change, th["candidate"]))
    started = time.perf_counter()
    ask_pairs, ask_split = set(range(len(drafts) - 1)), set(range(len(drafts)))
    for round_no in range(1, cfg.pass2_rounds + 1):
        same, split = await pass2_round(book, sents, title, profile, drafts, ask_pairs, ask_split, run)
        result = cb.apply_pass2(drafts, same, split, p_change, th["join"], th["split"])
        run.pass2.append(
            {"round": round_no, "drafts": [list(d) for d in drafts], "same": same, "split": split, "events": result.events}
        )
        drafts = result.drafts
        too_big = cb.oversized(drafts, sents.words, cfg.max_context_words)
        recheck = result.changed | too_big
        if not recheck:
            break
        ask_split = recheck
        ask_pairs = {k for k in recheck} | {k - 1 for k in recheck if k > 0}
        ask_pairs = {k for k in ask_pairs if k + 1 < len(drafts)}
    run.stats.setdefault("pass2", PassStats()).seconds = round(time.perf_counter() - started, 2)

    embedded = {
        a for a, _ in drafts
        if a > 0 and run.change[a] and cb.change_type(run.change[a]) == cb.EMBED_START
    }
    drafts, run.merge_small = cb.merge_small(drafts, sents.words, p_change, embedded, cfg.min_context_words)
    run.contexts = drafts

    await pass3(book, sents, title, profile, drafts, run)
    frames_allowed = profile != "expository"
    voice_at = [run.voice[a] if a > 0 else 0.0 for a, _ in drafts]
    kinds = [max(sorted(p), key=lambda o: p[o]) if p else None for p in run.kind]

    def build(back: dict[int, int | None]) -> cb.Tree:
        return cb.build_tree(
            drafts, run.nest, back, voice_at, kinds, sents.words, th, frames_allowed, cfg.max_context_words,
            returns_ask=th["returns"],
        )

    first = build({})
    started = time.perf_counter()
    await ask_back(book, sents, title, drafts, first.options, run)
    run.stats["pass3"].seconds += round(time.perf_counter() - started, 2)
    run.tree = build(back_targets(run)) if run.back else first
    return run


# ---------- output ----------


def segment_rows(run: ContextRun, sents: Sentences) -> list[dict]:
    """The contexts as segment rows: IDs `w03-02` (window of the first sentence,
    running number), sentence IDs, real parent, frame and narrative level. The
    same structure the rest of the pipeline reads from extraction."""
    assert run.tree is not None
    window_of = {}
    for w in run.windows:
        for i in range(w["owned"][0], w["owned"][1] + 1):
            window_of[i] = w["index"]
    ids: dict[int, str] = {}
    counter: dict[int, int] = {}
    rows = []
    for node in run.tree.contexts():
        w = window_of.get(node.start, 1)
        counter[w] = counter.get(w, 0) + 1
        ids[node.index] = f"w{w:02d}-{counter[w]:02d}"
    for node in run.tree.contexts():
        rows.append(
            {
                "id": ids[node.index],
                "chunk_id": ids[node.index].split("-")[0],
                "start": sents.ids[node.start],
                "end": sents.ids[node.end],
                "parent_id": ids.get(node.parent) if node.parent is not None else None,
                "narrative_level": node.level,
                "frame": node.frame,
                "kind": node.kind,
                "words": sum(sents.words[node.start : node.end + 1]),
            }
        )
    return rows


def run_json(run: ContextRun, sents: Sentences) -> dict:
    """Everything for the cache: the probabilities of all passes, every join,
    split and merge, the tree and the cost of each pass. No book text."""
    tree = run.tree
    return {
        "version": 1,
        "sentences": sents.ids,
        "windows": run.windows,
        "pass1": {"change": run.change, "voice": run.voice},
        "pass2": run.pass2,
        "merge_small": run.merge_small,
        "pass3": {
            "contexts": [list(c) for c in run.contexts],
            "nest": run.nest,
            "kind": run.kind,
            "back": {str(k): v for k, v in run.back.items()},
        },
        "tree": {
            "frames": [vars(f) for f in tree.frames] if tree else [],
            "events": tree.events if tree else [],
            "warnings": tree.warnings if tree else [],
        },
        "segments": segment_rows(run, sents) if tree else [],
        "stats": {name: vars(s) for name, s in run.stats.items()},
        "blocked_windows": run.blocked_windows,
    }
