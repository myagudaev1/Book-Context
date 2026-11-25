"""Builds contexts from Decision answers (segmenter decision, Phase B).

Pure functions: no model calls, no I/O. Sentences are addressed by their index
in reading order (0 .. n-1); ranges are inclusive (start, end).

    pass 1 answers -> cuts at local peaks (`peak_cuts`), protected cuts
                      (`protected_cuts`); pass 2 is dp_segmenter.py
    pass 2 fallback -> split of a draft still over the cap (`apply_splits`)
    pass 3 answers -> embedded passages (`reconcile_nest`, `resolve_ends`,
                      `fold_passages`), nesting tree and frames (`build_tree`)

Where a context starts is decided in pass 2 by dynamic programming over the
pass-1 probabilities. The tree enforces the maximum depth itself:
a level beyond 3 becomes a sibling and a warning, never an error.
"""

from dataclasses import dataclass, field
from typing import Literal

MAX_DEPTH = 3  # CLAUDE.md 2.1, counting narrative frames as levels
MAX_FRAME_LEVEL = 2

Range = tuple[int, int]  # inclusive sentence indexes
Nest = Literal["continues", "inside", "returns"]

# pass-1 change types that mean an embedded passage starts or ends
EMBED_START, EMBED_END, SAME = "embed_start", "embed_end", "same"
# pass-3 kinds that make a context an embedded passage (CLAUDE.md 2.1)
EMBEDDED_KINDS = ("story_within_story", "letter", "flashback", "dream")
LATER = "later"  # the passage-end option "it goes on past the listed contexts"


def top(probabilities: dict[str, float]) -> str | None:
    """The most probable option; ties go to the first in sorted order."""
    return max(sorted(probabilities), key=lambda k: probabilities[k]) if probabilities else None


# ---------- pass 1 ----------


def change_probability(probabilities: dict[str, float]) -> float:
    """Probability that a new context begins at this sentence: 1 - P(same)."""
    return 1.0 - probabilities.get(SAME, 0.0)


def change_type(probabilities: dict[str, float]) -> str:
    """The most probable kind of change, ignoring `same`."""
    changes = {k: v for k, v in probabilities.items() if k != SAME}
    return max(sorted(changes), key=lambda k: changes[k]) if changes else SAME


def cuts_from_pass1(p_change: list[float], candidate: float) -> list[int]:
    """Sentence indexes where a draft starts (besides 0). `p_change[i]` is the
    probability that sentence i starts a new context; p_change[0] is ignored."""
    return [i for i in range(1, len(p_change)) if p_change[i] >= candidate]


def peak_cuts(
    p_change: list[float], types: list[str], candidate: float, radius: int = 3, min_gap: int = 4
) -> list[int]:
    """Cuts at local peaks of the pass-1 change probability: a candidate (at or
    above `candidate`) is kept only if no sentence within `radius` on either
    side scores higher (ties go to the earlier sentence), and kept cuts are at
    least `min_gap` sentences apart, strongest first. `types[i]` is the change
    type at sentence i: the start and the end of an embedded passage never
    suppress each other, so a one-sentence letter keeps both of its cuts."""
    n = len(p_change)

    def partners(i: int, j: int) -> bool:
        a, b = sorted((i, j))
        return types[a] == EMBED_START and types[b] == EMBED_END

    def is_peak(i: int) -> bool:
        for j in range(max(1, i - radius), min(n, i + radius + 1)):
            if j == i or partners(i, j):
                continue
            if p_change[j] > p_change[i] or (p_change[j] == p_change[i] and j < i):
                return False
        return True

    peaks = [i for i in range(1, n) if p_change[i] >= candidate and is_peak(i)]
    kept: list[int] = []
    for i in sorted(peaks, key=lambda i: (-p_change[i], i)):
        if all(abs(i - k) >= min_gap or partners(i, k) for k in kept):
            kept.append(i)
    return sorted(kept)


def strong_starts(cuts: list[int], p_change: list[float], types: list[str], min_p: float) -> list[int]:
    """Pass-1 cuts where a letter, flashback, dream or told story begins with
    a change probability of at least `min_p`."""
    return [c for c in cuts if types[c] == EMBED_START and p_change[c] >= min_p]


def sentence_ends(answers: dict[int, dict[str, float]], listed: dict[int, list[int]]) -> dict[int, int | None]:
    """Where each passage ends, from the sentence-level end question: the index
    of the first sentence back in the story around it. `listed[start]` holds
    the sentence indexes offered as options "1", "2", ...; `later` or no
    answer gives None."""
    out: dict[int, int | None] = {}
    for start, offered in listed.items():
        best = top(answers.get(start) or {})
        out[start] = offered[int(best) - 1] if best is not None and best != LATER else None
    return out


def drafts_from_cuts(n: int, cuts: list[int]) -> list[Range]:
    starts = [0, *sorted({c for c in cuts if 0 < c < n})]
    ends = [s - 1 for s in starts[1:]] + [n - 1]
    return list(zip(starts, ends))


# ---------- pass 2 ----------


def protected_cuts(
    cuts: list[int],
    p_change: list[float],
    types: list[str],
    end_answers: dict[int, float],
    protect: float,
    extra: set[int] | None = None,
) -> tuple[set[int], set[int]]:
    """The cuts pass 2 must keep: a pass-1 cut where an embedded passage starts
    or ends with probability `protect` or more, a passage end from the
    sentence-level question answered with `protect` or more (`end_answers`:
    sentence -> probability), and `extra` (Haiku's cuts in refused windows).
    Returns (forced, exempt); exempt are the forced embedded starts, whose
    contexts may be short."""
    forced = {c for c in cuts if types[c] in (EMBED_START, EMBED_END) and p_change[c] >= protect}
    forced |= {e for e, p in end_answers.items() if p >= protect}
    forced |= set(extra or ())
    exempt = {c for c in forced if types[c] == EMBED_START}
    return forced, exempt


@dataclass
class Pass2Result:
    drafts: list[Range]
    changed: set[int]  # indexes into `drafts` of pieces made by this round (to check again)
    events: list[dict] = field(default_factory=list)


def split_point(draft: Range, p_change: list[float]) -> int | None:
    """The sentence inside the draft (not its first) with the strongest pass-1 change."""
    start, end = draft
    if end <= start:
        return None
    inner = range(start + 1, end + 1)
    return max(inner, key=lambda i: (p_change[i], -i))


def apply_splits(drafts: list[Range], p_split: dict[int, float], p_change: list[float], split: float) -> Pass2Result:
    """The split fallback: a draft whose `p_split` is above `split` is cut at
    its strongest pass-1 candidate. `changed` holds the new halves."""
    events: list[dict] = []
    out: list[Range] = []
    changed: set[int] = set()
    for k, draft in enumerate(drafts):
        at = split_point(draft, p_change) if p_split.get(k, 0.0) > split else None
        if at is None:
            out.append(draft)
            continue
        events.append({"op": "split", "range": list(draft), "at": at, "p": round(p_split[k], 4)})
        out += [(draft[0], at - 1), (at, draft[1])]
        changed |= {len(out) - 2, len(out) - 1}
    return Pass2Result(out, changed, events)


# ---------- size guards ----------


def words_in(rng: Range, words: list[int]) -> int:
    return sum(words[rng[0] : rng[1] + 1])


def oversized(drafts: list[Range], words: list[int], max_words: int) -> set[int]:
    return {k for k, d in enumerate(drafts) if words_in(d, words) > max_words}


# ---------- pass 3: embedded passages ----------

INSIDE: dict[str, float] = {"continues": 0.0, "inside": 1.0, "returns": 0.0}
CONTINUES: dict[str, float] = {"continues": 1.0, "inside": 0.0, "returns": 0.0}


def embedded_kind(kind: dict[str, float], threshold: float) -> str | None:
    """The context's kind if it is an embedded passage above `threshold`, else None."""
    best = top(kind)
    return best if best in EMBEDDED_KINDS and kind[best] > threshold else None


def reconcile_nest(
    nest: list[dict[str, float]],
    kinds: list[dict[str, float]],
    threshold: float,
    voice: list[float] | None = None,
    voice_threshold: float = 0.5,
    embed_start: list[bool] | None = None,
) -> tuple[list[dict[str, float]], list[dict]]:
    """Make `nest` agree with `kind`. A letter, flashback, dream or told story
    (kind above `threshold`) that `nest` calls a continuation counts as inside,
    unless the context before is already the same kind of passage: then it is
    the next part of that passage, and an "inside" there is one too.

    A told story needs a second sign before it is forced inside: a different
    narrator starts there (`voice[i]` at `voice_threshold` or more), or pass 1
    saw an embedded passage begin at its first sentence (`embed_start[i]`).
    In a book that is itself a told tale (Frankenstein is Victor's story to
    Walton) the kind question calls the narrator's ordinary scenes "a story
    within a story"; forcing those inside nested whole stretches of the book
    under one earlier scene. A story told in dialogue (Holmes's account of the
    wedding) keeps its pass-1 sign. Without `voice` the rule is as for the
    other kinds."""
    out = [dict(p) for p in nest]
    events: list[dict] = []
    for i in range(1, len(nest)):
        mine = embedded_kind(kinds[i], threshold) if i < len(kinds) else None
        if mine is None or not nest[i]:
            continue
        before = embedded_kind(kinds[i - 1], threshold)
        said = top(nest[i])
        if before is None and said == "continues" and mine == "story_within_story" and voice is not None:
            new_voice = i < len(voice) and voice[i] >= voice_threshold
            passage_begins = embed_start is not None and i < len(embed_start) and embed_start[i]
            if not (new_voice or passage_begins):
                events.append(
                    {"op": "keep_continues", "context": i, "kind": mine, "p_kind": kinds[i][mine], "voice": voice[i]}
                )
                continue
        if before is None and said == "continues":
            out[i] = dict(INSIDE)
            events.append({"op": "reconcile", "context": i, "to": "inside", "kind": mine, "p_kind": kinds[i][mine]})
        elif before == mine and said == "inside":
            out[i] = dict(CONTINUES)
            events.append({"op": "reconcile", "context": i, "to": "continues", "kind": mine, "p_kind": kinds[i][mine]})
    return out, events


def passages(nest: list[dict[str, float]]) -> list[int]:
    """Contexts where an embedded passage begins (their nest choice is inside)."""
    return [i for i in range(1, len(nest)) if nest[i] and top(nest[i]) == "inside"]


def resolve_ends(
    starts: list[int], answers: dict[int, dict[str, float]], embedded: list[bool], listed: int = 5
) -> dict[int, int | None]:
    """Where each passage ends: the index of the first context after it, or
    None if it runs to the end. `answers[i]` holds the end question's options
    `C<n>` (the story around it resumes at context n, 1-based) and `later`.
    For `later` (or no answer) the passage runs on through the following
    contexts that are themselves embedded passages and ends at the first one
    that is not."""
    n = len(embedded)
    out: dict[int, int | None] = {}
    for i in starts:
        probs = answers.get(i) or {}
        best = top(probs)
        if best is not None and best != LATER:
            out[i] = int(best[1:]) - 1
            continue
        j = i + 1 + (min(listed, n - 1 - i) if best == LATER else 0)
        while j < n and embedded[j]:
            j += 1
        out[i] = j if j < n else None
    return out


@dataclass
class Folded:
    ranges: list[Range]
    members: list[list[int]]  # the pass-3 contexts in each folded context
    ends: dict[int, int | None]  # folded index -> folded index of the first context after the passage
    events: list[dict] = field(default_factory=list)


def fold_passages(ranges: list[Range], ends: dict[int, int | None], words: list[int], max_words: int) -> Folded:
    """An embedded passage that spans several contexts and has at most
    `max_words` becomes one context (a told story with its scenes, a long
    letter); passages inside it go with it. Longer passages keep their parts."""
    n = len(ranges)
    group = list(range(n))  # the context each one is folded into
    events: list[dict] = []
    for i in sorted(ends):
        if group[i] != i:
            continue  # inside a passage folded already
        j = ends[i] if ends[i] is not None else n
        if j - i < 2:
            continue
        span = (ranges[i][0], ranges[j - 1][1])
        if words_in(span, words) > max_words:
            events.append({"op": "keep_parts", "contexts": [i, j - 1], "words": words_in(span, words)})
            continue
        for k in range(i + 1, j):
            group[k] = i
        events.append({"op": "fold", "contexts": [i, j - 1], "words": words_in(span, words)})
    starts = [k for k in range(n) if group[k] == k]
    position = {s: p for p, s in enumerate(starts)}
    new_index = [position[group[k]] for k in range(n)]
    members = [[k for k in range(n) if group[k] == s] for s in starts]
    folded_ranges = [(ranges[m[0]][0], ranges[m[-1]][1]) for m in members]
    new_ends: dict[int, int | None] = {}
    for i, j in ends.items():
        if group[i] != i:
            continue
        new_ends[new_index[i]] = None if j is None else new_index[j]
    return Folded(folded_ranges, members, new_ends, events)


# ---------- pass 3: the tree ----------


@dataclass
class Node:
    index: int  # position of the context in reading order
    start: int
    end: int
    parent: int | None = None  # real parent context (index)
    level: int = 0  # narrative frame level: 0 main narration, 1 a told story, 2 a story inside that
    frame: int | None = None  # frame id the context sits in directly
    resumes: int | None = None  # this context continues an earlier one (it is merged into it)
    kind: str | None = None


@dataclass
class Frame:
    id: int
    parent: int | None  # enclosing frame id
    level: int
    anchor: int  # the context just before the frame opened (where the text may return to)
    members: list[int] = field(default_factory=list)  # contexts directly inside


@dataclass
class Tree:
    nodes: list[Node]
    frames: list[Frame]
    warnings: list[str] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    # context index -> the earlier contexts it could return to, for contexts
    # whose probability of `returns` reached `returns_ask` (asked in pass 3b)
    options: dict[int, list[int]] = field(default_factory=dict)

    def contexts(self) -> list[Node]:
        """The surviving contexts (not merged into an earlier one), reading order."""
        return [n for n in self.nodes if n.resumes is None]


def depth(nodes: list[Node], node: Node) -> int:
    """1 for a top-level context; each enclosing frame and real parent adds 1."""
    d, walker = 1 + node.level, node
    while walker.parent is not None:
        walker = nodes[walker.parent]
        d += 1
    return d


def open_contexts(nodes: list[Node], frames: dict[int, Frame], current: int, limit: int = 3) -> list[int]:
    """Earlier contexts the text could return to from `current`, nearest
    first: its real ancestors, then the anchors of the frames it sits in."""
    found: list[int] = []
    node = nodes[current]
    walker = node
    while walker.parent is not None:
        found.append(walker.parent)
        walker = nodes[walker.parent]
    frame = frames.get(walker.frame) if walker.frame is not None else None
    while frame is not None:
        found.append(frame.anchor)
        anchor = nodes[frame.anchor]
        up = anchor
        while up.parent is not None:  # the anchor's own ancestors are open too
            found.append(up.parent)
            up = nodes[up.parent]
        frame = frames.get(anchor.frame) if anchor.frame is not None else None
    return list(dict.fromkeys(found))[:limit]


def build_tree(
    ranges: list[Range],
    nest: list[dict[str, float]],
    back: dict[int, int | None],
    voice: list[float],
    kinds: list[str | None],
    words: list[int],
    thresholds: dict[str, float],
    frames_allowed: bool = True,
    max_embed_words: int = 2500,
    returns_ask: float = 0.3,
    ends: dict[int, int | None] | None = None,
) -> Tree:
    """Nest the contexts. `nest[i]`: probabilities of continues / inside /
    returns for context i (ignored for i = 0); `back[i]`: the earlier context
    index it returns to (None: not asked or "other"); `voice[i]`: probability
    that context i is told by a different narrator than the text before it;
    `ends[i]`: for a passage that begins at i, the first context after it
    (None: it runs to the end of the book).

    - inside, same narrator, or a different narrator for one short passage
      that the text returns from right after (a letter read in a scene): a
      real child of the context before it;
    - inside with a different narrator that runs on (a told tale): a new
      narrative frame one level deeper, anchored at the context before;
    - returns: back to the chosen earlier context. A real ancestor resumes
      (the context is merged into it, its range grows); a frame anchor closes
      the frames down to it (the context becomes the anchor's sibling);
    - continues: the same place in the tree as the context before.
    A passage with a known end closes there and returns to the context it was
    inside (as a return to that context would); before its end, a "returns"
    is read as "continues". Anything that would go deeper than MAX_DEPTH
    becomes a sibling instead.
    """
    nodes = [Node(i, a, b, kind=kinds[i] if i < len(kinds) else None) for i, (a, b) in enumerate(ranges)]
    frames: dict[int, Frame] = {}
    warnings: list[str] = []
    events: list[dict] = []
    voice_th = thresholds.get("voice", 0.5)
    ends = ends or {}
    pending: list[tuple[int, int, int]] = []  # open passages: (start, first context after it, anchor)

    def choice(i: int) -> str:
        probs = nest[i] if i < len(nest) and nest[i] else {"continues": 1.0}
        return max(("continues", "inside", "returns"), key=lambda k: probs.get(k, 0.0))

    def place_like(node: Node, other: Node) -> None:
        node.parent, node.level, node.frame = other.parent, other.level, other.frame

    def returns_soon(i: int) -> bool:
        """The passage i is one context and the text returns right after it."""
        if i in ends:
            return ends[i] == i + 1 and words_in(ranges[i], words) <= max_embed_words
        return i + 1 < len(nodes) and choice(i + 1) == "returns" and words_in(ranges[i], words) <= max_embed_words

    def ancestors(node: Node) -> list[int]:
        found, walker = [], node
        while walker.parent is not None:
            found.append(walker.parent)
            walker = nodes[walker.parent]
        return found

    options_at: dict[int, list[int]] = {}
    current = 0  # the context the text is "in" now (a resumed context after a return)
    for i in range(1, len(nodes)):
        node, prev = nodes[i], nodes[current]
        decision = choice(i)
        closing = [p for p in pending if p[1] == i]
        if closing:
            start, _, target = min(closing)
            pending = [p for p in pending if p[0] < start]  # passages inside it close with it
            events.append({"op": "end", "passage": start, "at": i, "back_to": target})
            if decision == "inside":  # one passage ends and the next begins at once
                current, prev = target, nodes[target]
            else:
                if target in ancestors(prev):  # the interrupted context resumes
                    node.resumes = target
                    nodes[target].end = max(nodes[target].end, node.end)
                    events.append({"op": "resume", "context": i, "into": target})
                    current = target
                else:  # a frame anchor, or a passage kept as a sibling: back to its level
                    place_like(node, nodes[target])
                    events.append({"op": "close_frames", "context": i, "back_to": target})
                    current = i
                continue
        elif decision == "returns" and pending:
            events.append({"op": "ignore_return", "context": i})  # its passage has not ended yet
            decision = "continues"
        elif i < len(nest) and nest[i].get("returns", 0.0) >= returns_ask:
            options_at[i] = open_contexts(nodes, frames, current)
        new_voice = voice[i] >= voice_th if i < len(voice) else False
        if decision == "inside":
            as_frame = frames_allowed and new_voice and not returns_soon(i)
            if as_frame:
                level = prev.level + 1
                if level > MAX_FRAME_LEVEL or depth(nodes, Node(i, 0, 0, level=level)) > MAX_DEPTH:
                    warnings.append(f"C{i + 1}: a told story {level + 1} levels deep, kept as a sibling")
                    place_like(node, prev)
                else:
                    fid = len(frames) + 1
                    frames[fid] = Frame(fid, prev.frame, level, anchor=current)
                    node.parent, node.level, node.frame = None, level, fid
                    events.append({"op": "frame", "frame": fid, "at": i, "anchor": current})
            elif depth(nodes, prev) + 1 > MAX_DEPTH:
                warnings.append(f"C{i + 1}: nested {depth(nodes, prev) + 1} deep, kept as a sibling")
                place_like(node, prev)
            else:
                node.parent, node.level, node.frame = current, prev.level, prev.frame
            if ends.get(i) is not None:
                pending.append((i, ends[i], current))
            current = i
            continue
        if decision == "returns":
            options = open_contexts(nodes, frames, current)
            target = back.get(i)
            if target not in options:
                target = None
            if target is None and options:
                target = options[0]  # "other" or not asked: back one level
            if target is None:
                place_like(node, prev)
                current = i
                continue
            ancestors = []
            walker = prev
            while walker.parent is not None:
                ancestors.append(walker.parent)
                walker = nodes[walker.parent]
            if target in ancestors:  # the interrupted context resumes
                node.resumes = target
                nodes[target].end = max(nodes[target].end, node.end)
                events.append({"op": "resume", "context": i, "into": target})
                current = target
            else:  # a frame anchor: close the frames down to it
                place_like(node, nodes[target])
                events.append({"op": "close_frames", "context": i, "back_to": target})
                current = i
            continue
        place_like(node, prev)
        current = i

    # A parent contains its children even when the text never returns to it.
    for node in reversed(nodes):
        if node.resumes is None and node.parent is not None:
            parent = nodes[node.parent]
            parent.end = max(parent.end, node.end)
    for node in nodes:
        if node.resumes is None and node.frame is not None and node.parent is None:
            frames[node.frame].members.append(node.index)
    return Tree(nodes, list(frames.values()), warnings, events, {i: o for i, o in options_at.items() if o})
