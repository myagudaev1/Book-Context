"""Builds contexts from Decision answers (segmenter decision, Phase B).

Pure functions: no model calls, no I/O. Sentences are addressed by their index
in reading order (0 .. n-1); ranges are inclusive (start, end).

    pass 1 answers -> draft cuts at local peaks (`peak_cuts`, `drafts_from_cuts`)
    pass 2 answers -> join rounds (`join_round`, `pairs_around`), splits of
                      oversized drafts (`apply_pass2`), size guards (`merge_small`)
    pass 3 answers -> embedded passages (`reconcile_nest`, `resolve_ends`,
                      `fold_passages`), nesting tree and frames (`build_tree`)

The decision about where a context starts is made on whole drafts in pass 2,
pass 1 only proposes candidates. The tree enforces the maximum depth itself:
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


def add_end_cuts(cuts: list[int], ends: dict[int, int | None]) -> list[int]:
    """The cuts plus the sentences where passages end."""
    return sorted(set(cuts) | {e for e in ends.values() if e is not None})


def drafts_from_cuts(n: int, cuts: list[int]) -> list[Range]:
    starts = [0, *sorted({c for c in cuts if 0 < c < n})]
    ends = [s - 1 for s in starts[1:]] + [n - 1]
    return list(zip(starts, ends))


# ---------- pass 2 ----------


@dataclass
class Pass2Result:
    drafts: list[Range]
    changed: set[int]  # indexes into `drafts` of pieces made by this round (to check again)
    events: list[dict] = field(default_factory=list)


def join_round(drafts: list[Range], p_same: dict[int, float], join: float, chain: bool = False) -> Pass2Result:
    """One join round. `p_same[k]`: drafts k and k+1 are one context (only the
    pairs asked this round). Without `chain`, pairs above `join` are joined
    from the most probable down and a draft joins at most once per round, so
    separate pairwise answers never chain a long run of drafts into one. With
    `chain`, every pair above `join` joins and runs of drafts become one.
    `changed` holds the merged drafts, whose neighbouring pairs a next round
    asks again."""
    above = {k for k, p in p_same.items() if p > join}
    if chain:
        joined = above
    else:
        joined, used = set(), set()
        for k in sorted(above, key=lambda k: (-p_same[k], k)):
            if k in used or k + 1 in used:
                continue
            joined.add(k)
            used |= {k, k + 1}
    events: list[dict] = []
    out: list[Range] = []
    changed: set[int] = set()
    for k, draft in enumerate(drafts):
        if k - 1 in joined:  # this draft continues the one before
            events.append({"op": "join", "ranges": [list(drafts[k - 1]), list(draft)], "p": round(p_same[k - 1], 4)})
            out[-1] = (out[-1][0], draft[1])
            changed.add(len(out) - 1)
            continue
        out.append(draft)
    return Pass2Result(out, changed, events)


def pairs_around(changed: set[int], n_drafts: int) -> set[int]:
    """The neighbouring pairs (k, k+1) that touch a changed draft."""
    return {k for c in changed for k in (c - 1, c) if 0 <= k < n_drafts - 1}


def split_point(draft: Range, p_change: list[float]) -> int | None:
    """The sentence inside the draft (not its first) with the strongest pass-1 change."""
    start, end = draft
    if end <= start:
        return None
    inner = range(start + 1, end + 1)
    return max(inner, key=lambda i: (p_change[i], -i))


def apply_pass2(
    drafts: list[Range],
    p_same: dict[int, float],
    p_split: dict[int, float],
    p_change: list[float],
    join: float,
    split: float,
) -> Pass2Result:
    """One round. `p_same[k]`: drafts k and k+1 are one context; `p_split[k]`:
    draft k holds more than one. A split draft is cut at its strongest pass-1
    candidate and takes no join this round (its halves are asked again next
    round). Neighbours above the join threshold become one draft; joins chain."""
    events: list[dict] = []
    # (range, original draft index or None if made by a split)
    pieces: list[tuple[Range, int | None]] = []
    for k, draft in enumerate(drafts):
        at = split_point(draft, p_change) if p_split.get(k, 0.0) > split else None
        if at is None:
            pieces.append((draft, k))
            continue
        events.append({"op": "split", "range": list(draft), "at": at, "p": round(p_split[k], 4)})
        pieces += [((draft[0], at - 1), None), ((at, draft[1]), None)]

    out: list[Range] = []
    changed: set[int] = set()
    last_origin: int | None = None
    for rng, origin in pieces:
        if out and origin is not None and last_origin is not None and origin == last_origin + 1:
            p = p_same.get(last_origin, 0.0)
            if p > join:
                events.append({"op": "join", "ranges": [list(drafts[last_origin]), list(drafts[origin])], "p": round(p, 4)})
                out[-1] = (out[-1][0], rng[1])
                changed.add(len(out) - 1)
                last_origin = origin
                continue
        out.append(rng)
        if origin is None:
            changed.add(len(out) - 1)
        last_origin = origin
    return Pass2Result(out, changed, events)


# ---------- size guards ----------


def words_in(rng: Range, words: list[int]) -> int:
    return sum(words[rng[0] : rng[1] + 1])


def merge_small(
    drafts: list[Range],
    words: list[int],
    p_change: list[float],
    embedded: set[int],
    min_words: int,
) -> tuple[list[Range], list[dict]]:
    """Merge drafts under `min_words` into the neighbour they most likely share
    a context with: the side whose boundary has the lower pass-1 change
    probability. Drafts that start an embedded passage (`embedded`: their first
    sentence index) may be one sentence long and are left alone."""
    drafts = list(drafts)
    events: list[dict] = []
    while len(drafts) > 1:
        small = [
            k for k, d in enumerate(drafts)
            if words_in(d, words) < min_words and d[0] not in embedded
        ]
        if not small:
            break
        k = min(small, key=lambda k: (words_in(drafts[k], words), k))
        before = p_change[drafts[k][0]] if k > 0 else None  # boundary with the previous draft
        after = p_change[drafts[k + 1][0]] if k + 1 < len(drafts) else None
        into_previous = after is None or (before is not None and before <= after)
        other = k - 1 if into_previous else k + 1
        a, b = sorted((k, other))
        merged = (drafts[a][0], drafts[b][1])
        events.append({"op": "merge_small", "range": list(drafts[k]), "into": list(drafts[other])})
        drafts[a : b + 1] = [merged]
    return drafts, events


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
    nest: list[dict[str, float]], kinds: list[dict[str, float]], threshold: float
) -> tuple[list[dict[str, float]], list[dict]]:
    """Make `nest` agree with `kind`. A letter, flashback, dream or told story
    (kind above `threshold`) that `nest` calls a continuation counts as inside,
    unless the context before is already the same kind of passage: then it is
    the next part of that passage, and an "inside" there is one too."""
    out = [dict(p) for p in nest]
    events: list[dict] = []
    for i in range(1, len(nest)):
        mine = embedded_kind(kinds[i], threshold) if i < len(kinds) else None
        if mine is None or not nest[i]:
            continue
        before = embedded_kind(kinds[i - 1], threshold)
        said = top(nest[i])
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
