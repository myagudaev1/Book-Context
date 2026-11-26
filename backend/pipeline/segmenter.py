"""The decision segmenter (engine gemini_hybrid, segmenter decision; Phase B).

Gemini Decision answers closed questions about where contexts may change and
how they nest; `dp_segmenter` and `context_builder` turn the answers into
contexts. Three passes:

1. windows of about `window_tokens` of text, each owning a block of sentences
   and showing `context_tokens` before and after it: per sentence, "does a new
   context start here, and what changes first?". Cuts are kept only at local
   peaks of that probability;
   For each strong start of a letter, flashback, dream or told story, one
   small call asks at which of the next sentences the passage ends, and that
   sentence becomes a cut too. Cuts at `thresholds.protect` or more (pass-1
   change, or the end answer) are protected;
2. dynamic programming over the pass-1 probabilities (`dp_segmenter`): the
   cuts that maximise log p at cuts, log(1 - p) elsewhere and a log-normal
   length score per context, with the protected cuts forced and no context
   over `max_context_words`. No model call; a split question is asked only as
   a fallback for a draft still over the cap;
3. groups of final contexts: "how does this context relate to the one before
   it?", "what kind of passage is it?" and "is it told by a different
   narrator?"; then, for every embedded passage, "where does it end?", and
   "which earlier context does it return to?" for other likely returns.

The full rule of what makes a new context heads the shared input of pass 1
and of the split check, and every question of those repeats it in one line,
because a question cannot see the others. All windows and groups of one pass run in
parallel. Every probability is kept in a `ContextRun` so thresholds can be
tuned offline without new calls. No book text is logged; the text goes only
into the Decision calls.

Safety blocks (`DecisionBlocked`): a refused pass-1 window is split by Haiku
with the `extract_v4` path instead (`split_blocked_windows`); its segment
starts become protected cuts. A refused call of a later pass is skipped and
its defaults are used (no split, no passage end, the nesting pass 1
suggested). Both are counted in `stats.fallbacks`. When the whole result is
unusable (`unusable`), run.py replaces it with the Haiku segmenter.
"""

import asyncio
import time
from dataclasses import dataclass, field

from backend import llm
from backend.config import active_pass1, claude_concurrency, decision_templates, load_config
from backend.pipeline import context_builder as cb
from backend.pipeline import dp_segmenter as dp
from backend.pipeline.decisions import build_question
from backend.pipeline.chunk import make_chunks
from backend.pipeline.extract import extract_chunk
from backend.pipeline.sentences import render_range
from backend.pipeline.tokens import count_tokens
from backend.pipeline.validate import Index, validate_chunk
from backend.schemas import CarryOver, Chunk, DecisionQuestion, DecisionResult, NumberedBook, ProfileName, Segment

PROMPT = "decision_contexts"
WINDOW_PROMPT = "decision_windows"  # pass1 window
BACK_EXCERPT_SENTENCES = 2  # first and last sentences shown for each context a passage may return to
END_LISTED = 5  # the passage-end question offers the starts of this many following contexts
END_EXCERPT = (3, 2)  # first and last sentences shown for each context in the passage-end call
SPLIT_ROUNDS = 2  # split checks of oversized drafts after the join rounds
MIN_CONTEXTS = 3  # fewer contexts than this: the result is unusable (Haiku segmenter instead)
MIN_WORDS_PER_CONTEXT = 80  # more than one context per this many words on average: unusable too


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


def excerpt(book: NumberedBook, sents: Sentences, rng: cb.Range, head: int, tail: int) -> str:
    """The first `head` and last `tail` sentences of a range (all of it if short)."""
    a, b = rng
    if b - a + 1 <= head + tail:
        return text(book, sents, rng)
    parts = [text(book, sents, (a, a + head - 1))] if head else []
    if tail:
        parts.append("[...]\n" + text(book, sents, (b - tail + 1, b)))
    return "\n".join(parts)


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
    candidates: int = 0  # pass-1 sentences at or above the candidate threshold
    cuts: list[int] = field(default_factory=list)  # pass-1 cuts kept at local peaks
    sentence_end: dict[int, dict[str, float]] = field(default_factory=dict)  # sentence-level end answers, by start
    sentence_listed: dict[int, list[int]] = field(default_factory=dict)  # the sentences offered, by start
    end_cuts: dict[int, int] = field(default_factory=dict)  # passage start -> sentence where it ends (added cut)
    protected: list[int] = field(default_factory=list)  # forced cuts of pass 2
    pass2: dict = field(default_factory=dict)  # the dynamic programming: settings, forced, exempt, cuts, score
    splits: list[dict] = field(default_factory=list)  # split fallback rounds for drafts still over the cap
    contexts: list[cb.Range] = field(default_factory=list)  # after pass 2; pass-3 answers index these
    nest: list[dict[str, float]] = field(default_factory=list)
    kind: list[dict[str, float]] = field(default_factory=list)
    voice: list[float] = field(default_factory=list)  # per context: a different narrator than the one before
    reconcile: list[dict] = field(default_factory=list)
    end: dict[int, dict[str, float]] = field(default_factory=dict)  # passage-end answers, by passage start
    ends: dict[int, int | None] = field(default_factory=dict)  # resolved: first context after each passage
    folded: cb.Folded | None = None  # the contexts the tree is built on (indexes of `back` and the tree)
    back: dict[int, dict[str, float]] = field(default_factory=dict)
    tree: cb.Tree | None = None
    stats: dict[str, PassStats] = field(default_factory=dict)
    blocked_windows: list[int] = field(default_factory=list)
    haiku_windows: list[dict] = field(default_factory=list)  # blocked windows split by Haiku instead
    blocked_calls: dict[str, int] = field(default_factory=dict)  # later passes: refused calls, by stage
    # pass1 window only
    chunk_counts: list[dict] = field(default_factory=list)  # per chunk: owned range, count probabilities, expected
    window_answers: list[dict] = field(default_factory=list)  # per window: range, start and embed probabilities
    p_start: list[float] = field(default_factory=list)  # per sentence: max over windows, "a new context starts here"
    p_embed: list[float] = field(default_factory=list)  # per sentence: max over windows, "an embedded passage starts here"

    def p_change(self) -> list[float]:
        return [cb.change_probability(p) if i else 1.0 for i, p in enumerate(self.change)]

    def change_types(self) -> list[str]:
        return [cb.change_type(p) if i and p else cb.SAME for i, p in enumerate(self.change)]


@dataclass
class Words:
    """Profile-dependent wording inserted into the questions."""

    rules: str
    anchor: str
    action: str


def _words(profile: ProfileName) -> Words:
    templates = decision_templates(PROMPT)
    rules = templates["rules_by_profile"]["expository" if profile == "expository" else "fiction"]
    action = "a new idea, argument, example or anecdote" if profile == "expository" else "action"
    return Words(str(rules).strip(), str(templates["anchor_by_profile"][profile]).strip(), action)


INPUT_NOTE = (
    "Each sentence is prefixed with its ID in brackets. Lines such as <<CHAPTER ...>> "
    "and <<BREAK>> are markers, not sentences; paragraphs and chapters are only hints."
)


async def decide_or_skip(stage: str, shared: str, questions: list[DecisionQuestion], run: ContextRun) -> DecisionResult | None:
    """A Decision call of passes 2 and 3 (and the sentence-level ends). A
    safety block returns None and is counted; the caller uses its defaults."""
    try:
        return await llm.decide(stage, shared, questions)
    except llm.DecisionBlocked:
        run.blocked_calls[stage] = run.blocked_calls.get(stage, 0) + 1
        llm.note_fallback(stage)
        return None


# ---------- pass 1 ----------


async def pass1(book: NumberedBook, sents: Sentences, title: str, profile: ProfileName, run: ContextRun) -> None:
    cfg = load_config().segmenter_settings
    windows = make_windows(sents, cfg.window_tokens, cfg.context_tokens)
    words = _words(profile)
    stats = run.stats.setdefault("pass1", PassStats())
    run.change = [{} for _ in range(len(sents.ids))]

    async def one(window: Window) -> None:
        a, b = window.owned
        parts = [f"Book title: {title}", words.rules, INPUT_NOTE]
        if window.before:
            parts.append("=== Text before (for context only) ===\n" + text(book, sents, window.before))
        parts.append("=== Text to judge ===\n" + text(book, sents, window.owned))
        if window.after:
            parts.append("=== Text after (for context only) ===\n" + text(book, sents, window.after))
        questions = [
            build_question(PROMPT, "change", f"c{i}", cur=sents.ids[i], anchor=words.anchor)
            for i in range(max(a, 1), b + 1)
        ]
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

    started = time.perf_counter()
    await asyncio.gather(*(one(w) for w in windows))
    stats.seconds = round(time.perf_counter() - started, 2)
    run.windows = [{"index": w.index, "owned": list(w.owned)} for w in windows]


# ---------- pass 1 with pass1 window ----------


def chunk_windows(sents: Sentences, book: NumberedBook, context_tokens: int) -> list[Window]:
    """The hybrid chunks (about `hybrid_chunk_tokens`, cut between paragraphs)
    as pass-1 windows: each owns its sentences and shows `context_tokens` of
    read-only text before it."""
    position = {sid: i for i, sid in enumerate(sents.ids)}
    out = []
    for k, chunk in enumerate(make_chunks(book, load_config().hybrid_chunk_tokens), start=1):
        a, b = position[chunk.start], position[chunk.end]
        j, used = a, 0
        while j > 0 and used + sents.tokens[j - 1] <= context_tokens:
            j -= 1
            used += sents.tokens[j]
        out.append(Window(k, (a, b), (j, a - 1) if j < a else None, None))
    return out


def sentence_windows(a: int, b: int, size: int, step: int) -> list[cb.Range]:
    """Windows of `size` sentences every `step` sentences over a..b; the last
    one ends at b and no window lies inside the one before it."""
    out: list[cb.Range] = []
    start = a
    while True:
        end = min(b, start + size - 1)
        out.append((start, end))
        if end >= b:
            return out
        start += step


def window_probabilities(n: int, answers: list[dict]) -> tuple[list[float], list[float]]:
    """Per sentence, the maximum over the windows that contain it of the
    probability that a new context (an embedded passage) starts there.
    `answers`: per window {"start": {index: p}, "embed": {index: p}}."""
    p_start, p_embed = [0.0] * n, [0.0] * n
    for answer in answers:
        for i, p in answer["start"].items():
            p_start[int(i)] = max(p_start[int(i)], p)
        for i, p in answer["embed"].items():
            p_embed[int(i)] = max(p_embed[int(i)], p)
    return p_start, p_embed


def change_from_windows(p_start: float, p_embed: float) -> dict[str, float]:
    """A pass-1 answer in the per-sentence shape, so the later passes read it
    as before: a context starts with max(start, embed); the embedded share is
    the embed probability."""
    p = max(p_start, p_embed)
    embedded = min(p_embed, p)
    return {cb.SAME: round(1 - p, 4), "action": round(p - embedded, 4), cb.EMBED_START: round(embedded, 4)}


async def pass1_windows(book: NumberedBook, sents: Sentences, title: str, profile: ProfileName, run: ContextRun) -> list[Window]:
    """One Decision call per chunk: "how many contexts?" (score 1 to 8) and,
    per window of `window_sentences` sentences (step `window_step`), "where does
    a new context start?" and "where does an embedded passage start?" with the
    window's sentences plus `none` as options. Fills `run.change` in the
    per-sentence shape. Returns the chunks (blocked ones go to Haiku as in the
    sentence mode)."""
    cfg = load_config().segmenter_settings
    words = _words(profile)
    stats = run.stats.setdefault("pass1", PassStats())
    n = len(sents.ids)
    chunks = chunk_windows(sents, book, cfg.context_tokens)
    run.change = [{} for _ in range(n)]

    async def one(chunk: Window) -> None:
        a, b = chunk.owned
        parts = [f"Book title: {title}", words.rules, INPUT_NOTE]
        if chunk.before:
            parts.append("=== Text before (for context only) ===\n" + text(book, sents, chunk.before))
        parts.append("=== Text to judge ===\n" + text(book, sents, chunk.owned))
        questions = [build_question(WINDOW_PROMPT, "count", "count", anchor=words.anchor)]
        plan: list[tuple[int, list[int]]] = []
        for w, (lo, hi) in enumerate(sentence_windows(a, b, cfg.window_sentences, cfg.window_step)):
            listed = [i for i in range(lo, hi + 1) if i > 0]  # sentence 0 always starts a context
            if not listed:
                continue
            options = {str(k + 1): f"sentence {sents.ids[i]}" for k, i in enumerate(listed)}
            span = {"first": sents.ids[lo], "last": sents.ids[hi]}
            questions += [
                build_question(WINDOW_PROMPT, "window_start", f"s{w}", options=options, anchor=words.anchor, **span),
                build_question(WINDOW_PROMPT, "window_embed", f"e{w}", options=options, **span),
            ]
            plan.append((w, listed))
        try:
            result = await llm.decide("seg_pass1", "\n\n".join(parts), questions)
        except llm.DecisionBlocked:
            run.blocked_windows.append(chunk.index)
            llm.note_fallback("seg_pass1")
            return
        stats.add(result, len(questions))
        count = result.answers["count"]
        run.chunk_counts.append({
            "chunk": chunk.index, "owned": [a, b], "expected": round((count.score or 0.0) + 1, 4),
            "probabilities": {k: round(v, 4) for k, v in count.probabilities.items()},
        })
        for w, listed in plan:
            start, embed = result.answers[f"s{w}"].probabilities, result.answers[f"e{w}"].probabilities
            run.window_answers.append({
                "chunk": chunk.index, "range": [listed[0], listed[-1]],
                "start": {i: round(start.get(str(k + 1), 0.0), 4) for k, i in enumerate(listed)},
                "embed": {i: round(embed.get(str(k + 1), 0.0), 4) for k, i in enumerate(listed)},
                "none": [round(start.get("none", 0.0), 4), round(embed.get("none", 0.0), 4)],
            })

    started = time.perf_counter()
    await asyncio.gather(*(one(c) for c in chunks))
    stats.seconds = round(time.perf_counter() - started, 2)
    run.chunk_counts.sort(key=lambda c: c["chunk"])
    run.window_answers.sort(key=lambda w: w["range"][0])
    run.p_start, run.p_embed = window_probabilities(n, run.window_answers)
    for i in range(1, n):
        run.change[i] = change_from_windows(run.p_start[i], run.p_embed[i])
    run.windows = [{"index": c.index, "owned": list(c.owned)} for c in chunks]
    return chunks


async def ask_sentence_ends(
    book: NumberedBook, sents: Sentences, title: str, starts: list[int], run: ContextRun
) -> dict[int, int | None]:
    """For each strong pass-1 start of an embedded passage, one small call:
    "where does this passage end?", with the next `sentence_end_options`
    sentences and `later` as options. The input is the text from two
    sentences before the start to two after the last option. Calls run in
    parallel. Returns, per start, the first sentence back in the story (None:
    later)."""
    cfg = load_config().segmenter_settings
    n = len(sents.ids)
    stats = run.stats.setdefault("ends", PassStats())
    listed = {s: list(range(s + 1, min(n, s + 1 + cfg.sentence_end_options))) for s in starts}
    asked = [s for s in starts if listed[s]]

    async def one(s: int) -> None:
        lo, hi = max(0, s - 2), min(n - 1, s + cfg.sentence_end_options + 2)
        shared = "\n\n".join([f"Book title: {title}", INPUT_NOTE, text(book, sents, (lo, hi))])
        question = build_question(
            PROMPT,
            "sentence_end",
            f"x{s}",
            options={str(k + 1): f"sentence {sents.ids[i]}" for k, i in enumerate(listed[s])},
            start=sents.ids[s],
        )
        result = await decide_or_skip("seg_ends", shared, [question], run)
        if result is None:
            return  # no answer: the passage end stays open (as `later`)
        stats.add(result, 1)
        run.sentence_end[s] = {o: round(p, 4) for o, p in result.answers[question.key].probabilities.items()}

    started = time.perf_counter()
    await asyncio.gather(*(one(s) for s in asked))
    stats.seconds = round(time.perf_counter() - started, 2)
    run.sentence_listed = {s: listed[s] for s in asked}
    return cb.sentence_ends(run.sentence_end, run.sentence_listed)


# ---------- grouping ----------


def group_sizes(sizes: list[int], budget: int) -> list[list[int]]:
    """Consecutive indexes into `sizes` of about `budget` tokens each. Each
    group repeats the last item of the group before it, so every neighbouring
    pair appears together in one group."""
    out: list[list[int]] = []
    current: list[int] = []
    used = 0
    for k, size in enumerate(sizes):
        if current and used + size > budget:
            out.append(current)
            current, used = [current[-1]], sizes[current[-1]]
        current.append(k)
        used += size
    if current and (not out or current != out[-1][-1:]):
        out.append(current)
    return out


def groups(ranges: list[cb.Range], sents: Sentences, budget: int) -> list[list[int]]:
    """`group_sizes` over ranges of sentences, sized by their tokens."""
    return group_sizes([sum(sents.tokens[a : b + 1]) for a, b in ranges], budget)


# ---------- pass 2 ----------


def _draft_block(book: NumberedBook, sents: Sentences, drafts: list[cb.Range], k: int) -> tuple[str, int]:
    """The text of draft k for the shared input, with its token count."""
    a, b = drafts[k]
    header = f"=== Draft D{k + 1} (sentences {sents.ids[a]} to {sents.ids[b]}) ===\n"
    return header + text(book, sents, drafts[k]), sum(sents.tokens[a : b + 1])


async def ask_splits(
    book: NumberedBook, sents: Sentences, title: str, profile: ProfileName, drafts: list[cb.Range], which: set[int], run: ContextRun
) -> dict[int, float]:
    """"Does draft k hold more than one context?" for drafts still over the cap (fallback)."""
    cfg = load_config().segmenter_settings
    words = _words(profile)
    stats = run.stats.setdefault("pass2", PassStats())
    order = sorted(which)
    blocks = {k: _draft_block(book, sents, drafts, k) for k in order}
    split: dict[int, float] = {}

    async def one(ks: list[int]) -> None:
        questions = [
            build_question(PROMPT, "split", f"s{k}", a=f"D{k + 1}", action_change=words.action, anchor=words.anchor)
            for k in ks
        ]
        shared = "\n\n".join([f"Book title: {title}", words.rules, INPUT_NOTE] + [blocks[k][0] for k in ks])
        result = await decide_or_skip("seg_pass2", shared, questions, run)
        if result is None:
            return  # no answer: these drafts are not split
        stats.add(result, len(questions))
        for k in ks:
            split[k] = round(result.answers[f"s{k}"].p_yes, 4)

    # Every draft here is long, so groups rarely hold more than one; no overlap is needed.
    plan: list[list[int]] = []
    used = 0
    for k in order:
        size = blocks[k][1]
        if plan and used + size <= cfg.group_tokens:
            plan[-1].append(k)
            used += size
        else:
            plan.append([k])
            used = size
    await asyncio.gather(*(one(ks) for ks in plan))
    return split


async def pass2(
    book: NumberedBook,
    sents: Sentences,
    title: str,
    profile: ProfileName,
    p_change: list[float],
    forced: set[int],
    exempt: set[int],
    run: ContextRun,
) -> list[cb.Range]:
    """Dynamic programming over the pass-1 probabilities, then the split
    question for any draft still over the cap (only a draft the cap could not
    cut, so in practice none)."""
    cfg = load_config().segmenter_settings
    started = time.perf_counter()
    if run.chunk_counts or active_pass1() == "window":
        # pass1 window: no preferred length; each chunk's expected count pulls its number of cuts.
        counts = [dp.ChunkCount(c["owned"][0], c["owned"][1], c["expected"]) for c in run.chunk_counts]
        result = dp.best_cuts_counted(
            p_change, sents.words, counts, cfg.count_weight, cfg.max_context_words, 0.0, forced
        )
        settings_used = {"count_weight": cfg.count_weight, "max_words": cfg.max_context_words,
                         "targets": [round(c.target_cuts, 3) for c in counts]}
    else:
        shape = cfg.dp_for(profile)
        settings = dp.DPSettings(
            cut_price=shape.cut_price, preferred_words=shape.preferred_words, sigma=shape.sigma,
            max_words=cfg.max_context_words,
        )
        result = dp.best_cuts(p_change, sents.words, settings, forced, exempt)
        settings_used = vars(settings)
    run.pass2 = {
        "settings": settings_used, "forced": sorted(forced), "exempt": sorted(exempt),
        "cuts": result.cuts, "score": round(result.score, 4),
    }
    drafts = cb.drafts_from_cuts(run.n, result.cuts)
    too_big = cb.oversized(drafts, sents.words, cfg.max_context_words)
    for round_no in range(1, SPLIT_ROUNDS + 1):
        if not too_big:
            break
        split = await ask_splits(book, sents, title, profile, drafts, too_big, run)
        applied = cb.apply_splits(drafts, split, p_change, cfg.thresholds["split"])
        run.splits.append({"round": round_no, "drafts": [list(d) for d in drafts], "split": split, "events": applied.events})
        drafts = applied.drafts
        too_big = cb.oversized(drafts, sents.words, cfg.max_context_words) & applied.changed
    run.stats.setdefault("pass2", PassStats()).seconds = round(time.perf_counter() - started, 2)
    return drafts


# ---------- pass 3 ----------


def nest_from_pass1(change: dict[str, float]) -> dict[str, float]:
    """The nesting pass 1 suggests for a context start, used when the pass-3
    call was refused: the start of an embedded passage is inside, its end
    returns, anything else continues."""
    kind = cb.change_type(change) if change else cb.SAME
    if kind == cb.EMBED_START:
        return dict(cb.INSIDE)
    if kind == cb.EMBED_END:
        return {"continues": 0.0, "inside": 0.0, "returns": 1.0}
    return dict(cb.CONTINUES)


async def pass3(
    book: NumberedBook, sents: Sentences, title: str, profile: ProfileName, contexts: list[cb.Range], run: ContextRun
) -> None:
    cfg = load_config().segmenter_settings
    templates = decision_templates(PROMPT)
    kinds = list(templates["kinds_by_profile"][profile])
    stats = run.stats.setdefault("pass3", PassStats())
    run.nest = [{} for _ in contexts]
    run.kind = [{} for _ in contexts]
    run.voice = [0.0 for _ in contexts]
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
                questions.append(
                    build_question(PROMPT, "voice", f"v{k}", c=label[k], prev=label[k - 1], cur=sents.ids[contexts[k][0]])
                )
        shown = ([owned[0] - 1] if owned[0] > 0 else []) + owned  # the context before, for `nest` and `voice`
        shared = "\n\n".join([f"Book title: {title}", INPUT_NOTE] + [block(k) for k in shown])
        result = await decide_or_skip("seg_pass3", shared, questions, run)
        if result is None:
            for k in owned:  # no answer: the nesting pass 1 suggested, kind unknown
                run.nest[k] = nest_from_pass1(run.change[contexts[k][0]]) if k > 0 else {}
            return
        stats.add(result, len(questions))
        for k in owned:
            run.kind[k] = {o: round(p, 4) for o, p in result.answers[f"k{k}"].probabilities.items()}
            if k > 0:
                run.nest[k] = {o: round(p, 4) for o, p in result.answers[f"n{k}"].probabilities.items()}
                run.voice[k] = round(result.answers[f"v{k}"].p_yes, 4)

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


async def ask_ends(
    book: NumberedBook, sents: Sentences, title: str, contexts: list[cb.Range], starts: list[int], run: ContextRun
) -> None:
    """For each embedded passage: "where does it end?", with the starts of the
    next END_LISTED contexts and "later" as options. One call for all."""
    n = len(contexts)
    listed = {i: list(range(i + 1, min(n, i + 1 + END_LISTED))) for i in starts}
    asked = [i for i in starts if listed[i]]
    if not asked:
        return
    stats = run.stats.setdefault("pass3", PassStats())
    started = time.perf_counter()
    shown = sorted({k for i in asked for k in (i - 1, i, *listed[i]) if k >= 0})
    head, tail = END_EXCERPT
    shared = "\n\n".join(
        [f"Book title: {title}", INPUT_NOTE, "The opening and closing sentences of some contexts of the book, in reading order."]
        + [
            f"=== Context C{k + 1} (sentences {sents.ids[contexts[k][0]]} to {sents.ids[contexts[k][1]]}) ===\n"
            + excerpt(book, sents, contexts[k], head, tail)
            for k in shown
        ]
    )
    questions = [
        build_question(
            PROMPT,
            "end",
            f"e{i}",
            options={
                f"C{j + 1}": f"it ends before context C{j + 1}, which starts at sentence {sents.ids[contexts[j][0]]} "
                f"and is back in the story around it"
                for j in listed[i]
            },
            c=f"C{i + 1}",
        )
        for i in asked
    ]
    result = await decide_or_skip("seg_pass3", shared, questions, run)
    if result is None:
        return  # no answers: each passage ends at the first context that is not a passage
    stats.add(result, len(questions))
    for i in asked:
        run.end[i] = {o: round(p, 4) for o, p in result.answers[f"e{i}"].probabilities.items()}
    stats.seconds += round(time.perf_counter() - started, 2)


async def ask_back(
    book: NumberedBook, sents: Sentences, title: str, contexts: list[cb.Range], options: dict[int, list[int]], run: ContextRun
) -> None:
    """For each passage that may return to an earlier context, one choice among
    the contexts still open at that point (from a first tree), plus "other"."""
    if not options:
        return
    stats = run.stats.setdefault("pass3", PassStats())
    shown = sorted({k for i, opts in options.items() for k in (i, *opts)})
    shared = "\n\n".join(
        [f"Book title: {title}", "The opening and closing sentences of some contexts of the book, in reading order."]
        + [
            f"=== Context C{k + 1} ===\n"
            + excerpt(book, sents, contexts[k], BACK_EXCERPT_SENTENCES, 0 if k in options else BACK_EXCERPT_SENTENCES)
            for k in shown
        ]
    )
    questions = [
        build_question(PROMPT, "back", f"b{i}", options={f"C{k + 1}": "" for k in opts}, c=f"C{i + 1}")
        for i, opts in options.items()
        if opts
    ]
    if not questions:
        return
    result = await decide_or_skip("seg_pass3", shared, questions, run)
    if result is None:
        return  # no answers: the first tree stands
    stats.add(result, len(questions))
    for q in questions:
        run.back[int(q.key[1:])] = {o: round(p, 4) for o, p in result.answers[q.key].probabilities.items()}


def back_targets(run: ContextRun) -> dict[int, int | None]:
    out: dict[int, int | None] = {}
    for i, probs in run.back.items():
        best = max(sorted(probs), key=lambda o: probs[o])
        out[i] = None if best == "other" else int(best[1:]) - 1
    return out


# ---------- refused pass-1 windows: Haiku splits them ----------


def cuts_from_segments(segments: list[Segment], position: dict[str, int], a: int, b: int) -> dict[int, str]:
    """Cuts (sentence index -> pass-1 change type) from Haiku's segments of the
    range a..b: the start of every segment (an embedded start if it is
    nested), and the sentence after a nested segment whose parent goes on (the
    text returns there). The range start is a cut unless the first segment
    continues the text before it."""
    out: dict[int, str] = {}
    by_id = {s.id: s for s in segments}
    for s in sorted(segments, key=lambda s: (position[s.start], -position[s.end])):
        start, end = position[s.start], position[s.end]
        nested = s.parent_id is not None
        if start > 0 and not (start == a and s.continues_previous):
            out.setdefault(start, cb.EMBED_START if nested else "action")
        parent = by_id.get(s.parent_id) if nested else None
        if parent is not None and end + 1 <= min(b, position[parent.end]):
            out.setdefault(end + 1, cb.EMBED_END)
    return out


def window_chunk(book: NumberedBook, sents: Sentences, window: Window) -> Chunk:
    """A pass-1 window as an extraction chunk, with the text before it as read-only context."""
    paragraph_of = [k for k, p in enumerate(book.paragraphs) for _ in p.sentences]
    a, b = window.owned
    before = window.before
    return Chunk(
        index=window.index,
        id=f"b{window.index:02d}",
        start=sents.ids[a],
        end=sents.ids[b],
        first_paragraph=paragraph_of[a],
        last_paragraph=paragraph_of[b],
        tokens=sum(sents.tokens[a : b + 1]),
        carry_over=CarryOver(start=sents.ids[before[0]], end=sents.ids[before[1]]) if before else CarryOver(),
    )


async def split_blocked_windows(
    book: NumberedBook, sents: Sentences, title: str, profile: ProfileName, run: ContextRun,
    windows: list[Window] | None = None,
) -> set[int]:
    """Each pass-1 window the Decisions API refused is split by Haiku with the
    `extract_v4` path. Its sentences get pass-1 answers made from Haiku's
    segments (a cut is certain, every other sentence is `same`), so the later
    passes read the range like any other window. Returns the cuts, which
    stay protected. If Haiku fails too, the window is one context."""
    if not run.blocked_windows:
        return set()
    cfg = load_config().segmenter_settings
    windows = {w.index: w for w in (windows or make_windows(sents, cfg.window_tokens, cfg.context_tokens))}
    index = Index(book)
    semaphore = asyncio.Semaphore(claude_concurrency())
    cuts: set[int] = set()

    async def one(window: Window) -> None:
        a, b = window.owned
        chunk = window_chunk(book, sents, window)
        record: dict = {"window": window.index, "owned": [a, b]}
        try:
            async with semaphore:
                extraction = await extract_chunk(book, chunk, profile, title)
            segments, _ = validate_chunk(index, chunk, extraction)
        except llm.LLMError as err:
            segments, record["error"] = [], type(err).__name__
        found = cuts_from_segments(segments, index.position, a, b) if segments else ({a: "action"} if a > 0 else {})
        for i in range(max(a, 1), b + 1):
            run.change[i] = {found[i]: 1.0} if i in found else {cb.SAME: 1.0}
        record.update(segments=len(segments), cuts=sorted(found))
        run.haiku_windows.append(record)
        cuts.update(found)

    await asyncio.gather(*(one(windows[k]) for k in sorted(run.blocked_windows)))
    run.haiku_windows.sort(key=lambda r: r["window"])
    return cuts


def unusable(rows: list[dict], total_words: int) -> str | None:
    """Why the segmenter's contexts cannot be used for this book, or None:
    fewer than MIN_CONTEXTS contexts, or more than one context per
    MIN_WORDS_PER_CONTEXT words on average. run.py then splits the whole book
    with the Haiku segmenter instead."""
    if len(rows) < MIN_CONTEXTS:
        return f"only {len(rows)} context(s), at least {MIN_CONTEXTS} expected"
    if len(rows) * MIN_WORDS_PER_CONTEXT > total_words:
        return (
            f"{len(rows)} contexts for {total_words} words, more than one per "
            f"{MIN_WORDS_PER_CONTEXT} words on average"
        )
    return None


def fallback_warnings(run: ContextRun, sents: Sentences) -> list[str]:
    """Plain-language notes on every refused call, for book.warnings."""
    out = []
    for r in run.haiku_windows:
        a, b = r["owned"]
        where = f"window {r['window']} ({sents.ids[a]} to {sents.ids[b]})"
        if "error" in r:
            out.append(f"{where} was refused by the Decisions API and Haiku failed too ({r['error']}): kept as one context")
        else:
            out.append(f"{where} was refused by the Decisions API: split by Haiku extract_v4 ({r['segments']} segments)")
    for stage, count in sorted(run.blocked_calls.items()):
        out.append(f"{count} {stage} call(s) refused by the Decisions API: defaults used")
    return out


# ---------- the whole segmenter ----------


async def segment(book: NumberedBook, title: str, profile: ProfileName) -> ContextRun:
    cfg = load_config().segmenter_settings
    th = cfg.thresholds
    sents = Sentences.of(book)
    run = ContextRun(n=len(sents.ids))
    window = active_pass1() == "window"
    if window:
        chunks = await pass1_windows(book, sents, title, profile, run)
        haiku = await split_blocked_windows(book, sents, title, profile, run, chunks)
    else:
        await pass1(book, sents, title, profile, run)
        haiku = await split_blocked_windows(book, sents, title, profile, run)
    p_change = run.p_change()
    types = run.change_types()
    run.candidates = len(cb.cuts_from_pass1(p_change, th["candidate"]))
    # Haiku's cuts in refused windows are kept as they are (no peak picking).
    run.cuts = sorted(set(cb.peak_cuts(p_change, types, th["candidate"], cfg.peak_radius, cfg.min_cut_gap)) | haiku)

    # Strong starts of a letter, flashback, dream or told story: where does each end?
    # (Haiku already gave the ends of the passages in refused windows.)
    strength = list(p_change)  # how likely each sentence starts a context: pass 1, or the sentence-level end answer
    if window:
        # The embed question answers directly: a passage starts where its own probability is strong.
        starts = [i for i in range(1, run.n) if run.p_embed[i] >= th["passage_start"] and i not in haiku]
        run.cuts = sorted(set(run.cuts) | set(starts))
    else:
        starts = [c for c in cb.strong_starts(run.cuts, p_change, types, th["passage_start"]) if c not in haiku]
    ends = await ask_sentence_ends(book, sents, title, starts, run) if starts else {}
    end_answers: dict[int, float] = {}
    for start, end in ends.items():
        if end is not None:
            run.end_cuts[start] = end
            option = str(run.sentence_listed[start].index(end) + 1)
            end_answers[end] = max(end_answers.get(end, 0.0), run.sentence_end[start][option])
            strength[end] = max(strength[end], run.sentence_end[start][option])
    if window:
        # Passage starts at `protect` or more (embed probability) and confident passage ends are forced.
        forced = {i for i in starts if run.p_embed[i] >= th["protect"]}
        forced |= {e for e, p in end_answers.items() if p >= th["protect"]} | haiku
        exempt = set(forced) & set(starts)
    else:
        forced, exempt = cb.protected_cuts(run.cuts, p_change, types, end_answers, th["protect"], haiku)
    run.protected = sorted(forced)
    drafts = run.contexts = await pass2(book, sents, title, profile, strength, forced, exempt, run)

    await pass3(book, sents, title, profile, drafts, run)
    embedded_th = th.get("embedded_kind", 0.5)
    begins = [bool(run.change[a]) and cb.change_type(run.change[a]) == cb.EMBED_START for a, _ in drafts]
    nest, run.reconcile = cb.reconcile_nest(run.nest, run.kind, embedded_th, run.voice, th.get("voice", 0.5), begins)
    starts = cb.passages(nest)
    await ask_ends(book, sents, title, drafts, starts, run)
    is_embedded = [cb.embedded_kind(k, embedded_th) is not None for k in run.kind]
    run.ends = cb.resolve_ends(starts, run.end, is_embedded, END_LISTED)
    folded = run.folded = cb.fold_passages(drafts, run.ends, sents.words, cfg.max_context_words)

    first_of = [m[0] for m in folded.members]
    frames_allowed = profile != "expository"
    tree_nest = [nest[k] for k in first_of]
    tree_voice = [run.voice[k] for k in first_of]
    tree_kinds = [cb.top(run.kind[k]) for k in first_of]

    def build(back: dict[int, int | None]) -> cb.Tree:
        return cb.build_tree(
            folded.ranges, tree_nest, back, tree_voice, tree_kinds, sents.words, th, frames_allowed,
            cfg.max_context_words, returns_ask=th["returns"], ends=folded.ends,
        )

    first = build({})
    started = time.perf_counter()
    await ask_back(book, sents, title, folded.ranges, first.options, run)
    run.stats.setdefault("pass3", PassStats()).seconds += round(time.perf_counter() - started, 2)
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
    split, merge, passage end and fold, the tree and the cost of each pass.
    Pass-3 answers index `pass3.contexts`; `back` and the tree index
    `pass3.folded.ranges`. No book text."""
    tree = run.tree
    folded = run.folded
    return {
        "version": 3,
        "sentences": sents.ids,
        "windows": run.windows,
        "pass1": {
            "change": run.change,
            "candidates": run.candidates,
            "cuts": run.cuts,
            "sentence_end": {str(k): v for k, v in run.sentence_end.items()},
            "sentence_listed": {str(k): v for k, v in run.sentence_listed.items()},
            "end_cuts": {str(k): v for k, v in run.end_cuts.items()},
            "protected": run.protected,
        },
        "pass2": run.pass2,
        "splits": run.splits,
        "pass3": {
            "contexts": [list(c) for c in run.contexts],
            "nest": run.nest,
            "kind": run.kind,
            "voice": run.voice,
            "reconcile": run.reconcile,
            "end": {str(k): v for k, v in run.end.items()},
            "ends": {str(k): v for k, v in run.ends.items()},
            "folded": {
                "ranges": [list(r) for r in folded.ranges],
                "members": folded.members,
                "ends": {str(k): v for k, v in folded.ends.items()},
                "events": folded.events,
            } if folded else None,
            "back": {str(k): v for k, v in run.back.items()},
        },
        "tree": {
            "frames": [vars(f) for f in tree.frames] if tree else [],
            "events": tree.events if tree else [],
            "warnings": tree.warnings if tree else [],
        },
        "segments": segment_rows(run, sents) if tree else [],
        "stats": {name: vars(s) for name, s in run.stats.items()},
        "pass1_mode": "window" if run.chunk_counts or run.window_answers else "sentence",
        "chunk_counts": run.chunk_counts,
        "window_answers": [{**w, "start": {str(k): v for k, v in w["start"].items()},
                            "embed": {str(k): v for k, v in w["embed"].items()}} for w in run.window_answers],
        "blocked_windows": run.blocked_windows,
        "haiku_windows": run.haiku_windows,
        "blocked_calls": run.blocked_calls,
    }
