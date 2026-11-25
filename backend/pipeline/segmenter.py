"""The decision segmenter (engine gemini_hybrid, segmenter decision; Phase B).

Gemini Decision answers closed questions about where contexts may change and
how they nest; `context_builder` turns the answers into contexts. Three passes:

1. windows of about `window_tokens` of text, each owning a block of sentences
   and showing `context_tokens` before and after it: per sentence, "does a new
   context start here, and what changes first?". Cuts are kept only at local
   peaks of that probability;
   For each strong start of a letter, flashback, dream or told story, one
   small call asks at which of the next sentences the passage ends, and that
   sentence becomes a cut too. Cuts at `thresholds.protect` or more (pass-1
   change, or the end answer) are protected;
2. join rounds over neighbouring drafts: "are these two drafts one context?",
   never across a protected cut, joining the most probable pairs above
   `thresholds.join` first (or every such pair, with `join_chain`) and asking
   again only around each join, at most `pass2_rounds` rounds; then a split
   check for drafts over `max_context_words`;
3. groups of final contexts: "how does this context relate to the one before
   it?", "what kind of passage is it?" and "is it told by a different
   narrator?"; then, for every embedded passage, "where does it end?", and
   "which earlier context does it return to?" for other likely returns.

The full rule of what makes a new context heads the shared input of passes 1
and 2, and every question of those passes repeats it in one line, because a
question cannot see the others. All windows and groups of one pass run in
parallel. Every probability is kept in a `ContextRun` so thresholds can be
tuned offline without new calls. No book text is logged; the text goes only
into the Decision calls.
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
END_LISTED = 5  # the passage-end question offers the starts of this many following contexts
END_EXCERPT = (3, 2)  # first and last sentences shown for each context in the passage-end call
SPLIT_ROUNDS = 2  # split checks of oversized drafts after the join rounds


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


def token_excerpt(sents: Sentences, rng: cb.Range, budget: int) -> tuple[cb.Range, cb.Range] | None:
    """For a range over three times `budget` tokens: its first and last stretch
    of about `budget` tokens each (at least one sentence). None if it is short."""
    a, b = rng
    if sum(sents.tokens[a : b + 1]) <= 3 * budget:
        return None
    h, used = a, 0
    while h <= b and used + sents.tokens[h] <= budget:
        used += sents.tokens[h]
        h += 1
    h = max(h, a + 1)  # head is a .. h-1
    t, used = b + 1, 0
    while t - 1 >= h and used + sents.tokens[t - 1] <= budget:
        t -= 1
        used += sents.tokens[t]
    t = min(t, b)  # tail is t .. b
    return (a, h - 1), (t, b)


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
    protected: list[int] = field(default_factory=list)  # cuts pass 2 never joins away
    pass2: list[dict] = field(default_factory=list)  # per join round: drafts, same, events
    splits: list[dict] = field(default_factory=list)  # per split round of oversized drafts
    merge_small: list[dict] = field(default_factory=list)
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
        result = await llm.decide("seg_ends", shared, [question])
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


def runs_of(indexes: set[int]) -> list[list[int]]:
    """Sorted indexes split into runs of consecutive numbers."""
    out: list[list[int]] = []
    for k in sorted(indexes):
        if out and k == out[-1][-1] + 1:
            out[-1].append(k)
        else:
            out.append([k])
    return out


# ---------- pass 2 ----------


def _draft_block(book: NumberedBook, sents: Sentences, drafts: list[cb.Range], k: int, budget: int | None) -> tuple[str, int]:
    """The text of draft k for the shared input (head and tail only if `budget`
    is set and the draft is long), with its token count."""
    a, b = drafts[k]
    header = f"=== Draft D{k + 1} (sentences {sents.ids[a]} to {sents.ids[b]}) ===\n"
    cut = token_excerpt(sents, drafts[k], budget) if budget else None
    if cut is None:
        return header + text(book, sents, drafts[k]), sum(sents.tokens[a : b + 1])
    (h0, h1), (t0, t1) = cut
    body = text(book, sents, (h0, h1)) + "\n[... middle of the draft left out ...]\n" + text(book, sents, (t0, t1))
    return header + body, sum(sents.tokens[h0 : h1 + 1]) + sum(sents.tokens[t0 : t1 + 1])


async def ask_joins(
    book: NumberedBook,
    sents: Sentences,
    title: str,
    profile: ProfileName,
    drafts: list[cb.Range],
    pairs: set[int],
    round_no: int,
    run: ContextRun,
) -> dict[int, float]:
    """"Are drafts k and k+1 one context?" for each pair in `pairs`. Only the
    drafts of those pairs are shown; after the first round, long drafts are
    shown as their first and last part."""
    cfg = load_config().segmenter_settings
    words = _words(profile)
    stats = run.stats.setdefault("pass2", PassStats())
    budget = cfg.excerpt_tokens if round_no > 1 else None
    blocks = {k: _draft_block(book, sents, drafts, k, budget) for k in {d for p in pairs for d in (p, p + 1)}}
    plan: list[tuple[list[int], list[int]]] = []  # (drafts shown, pairs asked)
    asked: set[int] = set()
    for chain in runs_of(set(blocks)):
        for group in group_sizes([blocks[k][1] for k in chain], cfg.group_tokens):
            shown = [chain[g] for g in group]
            mine = [k for k in shown if k in pairs and k + 1 in shown and k not in asked]
            asked |= set(mine)
            if mine:
                plan.append((shown, mine))
    same: dict[int, float] = {}

    async def one(shown: list[int], mine: list[int]) -> None:
        questions = [
            build_question(PROMPT, "same", f"j{k}", a=f"D{k + 1}", b=f"D{k + 2}", anchor=words.anchor) for k in mine
        ]
        shared = "\n\n".join([f"Book title: {title}", words.rules, INPUT_NOTE] + [blocks[k][0] for k in shown])
        result = await llm.decide("seg_pass2", shared, questions)
        stats.add(result, len(questions))
        for k in mine:
            same[k] = round(result.answers[f"j{k}"].p_yes, 4)

    await asyncio.gather(*(one(shown, mine) for shown, mine in plan))
    return same


async def ask_splits(
    book: NumberedBook, sents: Sentences, title: str, profile: ProfileName, drafts: list[cb.Range], which: set[int], run: ContextRun
) -> dict[int, float]:
    """"Does draft k hold more than one context?" for the oversized drafts."""
    cfg = load_config().segmenter_settings
    words = _words(profile)
    stats = run.stats.setdefault("pass2", PassStats())
    order = sorted(which)
    blocks = {k: _draft_block(book, sents, drafts, k, None) for k in order}
    split: dict[int, float] = {}

    async def one(ks: list[int]) -> None:
        questions = [
            build_question(PROMPT, "split", f"s{k}", a=f"D{k + 1}", action_change=words.action, anchor=words.anchor)
            for k in ks
        ]
        shared = "\n\n".join([f"Book title: {title}", words.rules, INPUT_NOTE] + [blocks[k][0] for k in ks])
        result = await llm.decide("seg_pass2", shared, questions)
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
    drafts: list[cb.Range],
    protected: set[int],
    run: ContextRun,
) -> list[cb.Range]:
    """Join rounds, then the split check of oversized drafts. A pair whose
    second draft starts at a `protected` sentence is never asked or joined."""
    cfg = load_config().segmenter_settings
    th = cfg.thresholds
    p_change = run.p_change()
    started = time.perf_counter()

    def open_pairs(drafts: list[cb.Range], pairs: set[int]) -> set[int]:
        return {k for k in pairs if drafts[k + 1][0] not in protected}

    pairs = open_pairs(drafts, set(range(len(drafts) - 1)))
    for round_no in range(1, cfg.pass2_rounds + 1):
        if not pairs:
            break
        same = await ask_joins(book, sents, title, profile, drafts, pairs, round_no, run)
        result = cb.join_round(drafts, same, th["join"], chain=cfg.join_chain)
        run.pass2.append(
            {"round": round_no, "drafts": [list(d) for d in drafts], "same": same, "events": result.events}
        )
        if not result.events:
            break
        drafts = result.drafts
        pairs = open_pairs(drafts, cb.pairs_around(result.changed, len(drafts)))
    too_big = cb.oversized(drafts, sents.words, cfg.max_context_words)
    for round_no in range(1, SPLIT_ROUNDS + 1):
        if not too_big:
            break
        split = await ask_splits(book, sents, title, profile, drafts, too_big, run)
        result = cb.apply_pass2(drafts, {}, split, p_change, th["join"], th["split"])
        run.splits.append({"round": round_no, "drafts": [list(d) for d in drafts], "split": split, "events": result.events})
        drafts = result.drafts
        too_big = cb.oversized(drafts, sents.words, cfg.max_context_words) & result.changed
    run.stats.setdefault("pass2", PassStats()).seconds = round(time.perf_counter() - started, 2)
    return drafts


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
        result = await llm.decide("seg_pass3", shared, questions)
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
    result = await llm.decide("seg_pass3", shared, questions)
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
    types = run.change_types()
    run.candidates = len(cb.cuts_from_pass1(p_change, th["candidate"]))
    run.cuts = cb.peak_cuts(p_change, types, th["candidate"], cfg.peak_radius, cfg.min_cut_gap)

    # Strong starts of a letter, flashback, dream or told story: where does each end?
    strength = list(p_change)  # how sure each cut is: pass 1, or the sentence-level end answer
    starts = cb.strong_starts(run.cuts, p_change, types, th["passage_start"])
    ends = await ask_sentence_ends(book, sents, title, starts, run) if starts else {}
    for start, end in ends.items():
        if end is not None:
            run.end_cuts[start] = end
            option = str(run.sentence_listed[start].index(end) + 1)
            strength[end] = max(strength[end], run.sentence_end[start][option])
    cuts = cb.add_end_cuts(run.cuts, ends)
    run.protected = [c for c in cuts if strength[c] >= th["protect"]]
    drafts = await pass2(book, sents, title, profile, cb.drafts_from_cuts(run.n, cuts), set(run.protected), run)

    embedded = {
        a for a, _ in drafts
        if a > 0 and run.change[a] and cb.change_type(run.change[a]) == cb.EMBED_START
    }
    drafts, run.merge_small = cb.merge_small(drafts, sents.words, strength, embedded, cfg.min_context_words)
    run.contexts = drafts

    await pass3(book, sents, title, profile, drafts, run)
    embedded_th = th.get("embedded_kind", 0.5)
    nest, run.reconcile = cb.reconcile_nest(run.nest, run.kind, embedded_th)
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
        "version": 2,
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
        "merge_small": run.merge_small,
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
        "blocked_windows": run.blocked_windows,
    }
