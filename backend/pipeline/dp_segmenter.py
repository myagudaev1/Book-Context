"""Pass 2 of the decision segmenter as dynamic programming (segmenter decision).

Pure functions: no model calls, no I/O. Sentences are addressed by their index
in reading order (0 .. n-1); sentence 0 always starts a context.

Input: the pass-1 probability that each sentence starts a new context, the
word count of each sentence, and the protected cuts. Output: the cut
positions (the first sentence of every context but the first) that maximise

    sum over cuts of log(p)
  + sum over the other sentences of log(1 - p)
  + sum over contexts of a length score
  - cut_price per cut

The length score is log-normal on the context's words,
-(ln(words) - ln(preferred_words))^2 / (2 * sigma^2): contexts far shorter or
longer than `preferred_words` cost more. A context that starts at a protected
embedded start (a letter, flashback, dream or told story) is not penalised
for being short. Protected cuts are always cuts, and no context is longer
than `max_words` (a single sentence longer than that is its own context).

Standard O(n x max length) dynamic programming over context ends.
"""

import math
from dataclasses import dataclass

EPS = 1e-4  # probabilities are clipped to [EPS, 1 - EPS] so every log is finite


@dataclass(frozen=True)
class DPSettings:
    cut_price: float = 0.0
    preferred_words: float = 450.0
    sigma: float = 0.8
    max_words: int = 2500


@dataclass
class DPResult:
    cuts: list[int]  # first sentence of every context after the first, ascending
    score: float


def length_score(words: int, preferred: float, sigma: float) -> float:
    """Log-normal on words: 0 at `preferred`, falling off on both sides."""
    return -((math.log(max(words, 1)) - math.log(preferred)) ** 2) / (2 * sigma**2)


def best_cuts(
    p_change: list[float],
    words: list[int],
    settings: DPSettings,
    forced: set[int] | frozenset[int] = frozenset(),
    exempt: set[int] | frozenset[int] = frozenset(),
) -> DPResult:
    """The best segmentation. `p_change[i]`: probability that sentence i starts
    a new context (index 0 is ignored). `forced`: sentences that must start a
    context. `exempt`: starts whose context is not penalised for being shorter
    than `preferred_words` (protected embedded starts)."""
    n = len(p_change)
    if n == 0:
        return DPResult([], 0.0)
    p = [min(1 - EPS, max(EPS, x)) for x in p_change]
    cut_gain = [0.0] + [math.log(p[i]) - settings.cut_price for i in range(1, n)]
    stay = [0.0] + [math.log(1 - p[i]) for i in range(1, n)]
    stay_before = [0.0] * (n + 1)  # stay_before[k] = sum of stay[0 .. k-1]
    for i in range(n):
        stay_before[i + 1] = stay_before[i] + stay[i]
    words_before = [0] * (n + 1)
    for i in range(n):
        words_before[i + 1] = words_before[i] + words[i]
    # floor[j]: the last sentence at or before j that must start a context.
    must = {0} | {f for f in forced if 0 < f < n}
    floor = [0] * n
    last = 0
    for j in range(n):
        if j in must:
            last = j
        floor[j] = last

    def context_score(i: int, j: int) -> float:
        """Context of sentences i .. j-1."""
        size = words_before[j] - words_before[i]
        shape = length_score(size, settings.preferred_words, settings.sigma)
        if i in exempt and size < settings.preferred_words:
            shape = 0.0
        return cut_gain[i] + stay_before[j] - stay_before[i + 1] + shape

    best = [-math.inf] * (n + 1)
    start_of = [0] * (n + 1)  # start_of[j]: first sentence of the context that ends at j-1
    best[0] = 0.0
    for j in range(1, n + 1):
        lowest = floor[j - 1]
        for i in range(j - 1, lowest - 1, -1):
            if i < j - 1 and words_before[j] - words_before[i] > settings.max_words:
                break  # longer contexts only get longer
            if best[i] == -math.inf:
                continue
            score = best[i] + context_score(i, j)
            if score > best[j]:
                best[j], start_of[j] = score, i
    cuts: list[int] = []
    j = n
    while j > 0:
        i = start_of[j]
        if i > 0:
            cuts.append(i)
        j = i
    return DPResult(sorted(cuts), best[n])


# ---------- pass1 window: cuts pulled towards each chunk's expected count ----------


@dataclass(frozen=True)
class ChunkCount:
    """A chunk of sentences first..last and its expected number of contexts
    (the probability-weighted score of "how many contexts does it hold?")."""

    first: int
    last: int
    expected: float

    @property
    def target_cuts(self) -> float:
        """Cuts expected strictly inside the chunk: a context that began before
        it counts as one of its contexts, so one context means no cut."""
        return max(0.0, self.expected - 1.0)


def best_cuts_counted(
    p_change: list[float],
    words: list[int],
    chunks: list[ChunkCount],
    weight: float,
    max_words: int = 2500,
    cut_price: float = 0.0,
    forced: set[int] | frozenset[int] = frozenset(),
) -> DPResult:
    """The best segmentation without a preferred length: log p at cuts,
    log(1 - p) elsewhere, `cut_price` per cut, and `weight` times
    |cuts inside the chunk - target_cuts| for every chunk. A cut at a chunk's
    first sentence is not inside it (it does not change its count). Sentences
    in no chunk (a chunk whose count is unknown) are not counted. Forced cuts
    are kept and no context is over `max_words`.

    The penalty is convex in the number of cuts, so a chunk only needs to know
    its count up to ceil(target): every cut beyond that costs `weight` more.
    State: (context start, the chunk's count so far, capped there)."""
    n = len(p_change)
    if n == 0:
        return DPResult([], 0.0)
    p = [min(1 - EPS, max(EPS, x)) for x in p_change]
    cut_gain = [0.0] + [math.log(p[i]) - cut_price for i in range(1, n)]
    stay_before = [0.0] * (n + 1)
    for i in range(n):
        stay_before[i + 1] = stay_before[i] + (math.log(1 - p[i]) if i else 0.0)
    words_before = [0] * (n + 1)
    for i in range(n):
        words_before[i + 1] = words_before[i] + words[i]
    chunk_of = [-1] * n
    for c, ch in enumerate(chunks):
        for i in range(max(0, ch.first), min(n - 1, ch.last) + 1):
            chunk_of[i] = c
    counted = [i > 0 and chunk_of[i] >= 0 and i != chunks[chunk_of[i]].first for i in range(n)]
    target = [ch.target_cuts for ch in chunks]
    cap = [math.ceil(t) for t in target]

    def states(i: int) -> int:
        return cap[chunk_of[i]] + 1 if chunk_of[i] >= 0 else 1

    def add_cut(k: int, c: int) -> tuple[int, float]:
        """One more cut inside chunk c whose count state is k: (new state, extra penalty)."""
        if k >= cap[c]:
            return cap[c], weight
        t = target[c]
        return k + 1, weight * (abs(k + 1 - t) - abs(k - t))

    must = {0} | {f for f in forced if 0 < f < n}
    floor = [0] * n
    last = 0
    for j in range(n):
        if j in must:
            last = j
        floor[j] = last

    best: list[list[float]] = [[-math.inf] * states(i) for i in range(n)]
    back: list[list[tuple[int, int] | None]] = [[None] * states(i) for i in range(n)]
    best[0][0] = -weight * sum(target)  # every chunk starts with no cut: |0 - target| each
    end_score, end_from = -math.inf, (0, 0)
    for j in range(1, n + 1):
        lowest = floor[j - 1]
        for i in range(j - 1, lowest - 1, -1):
            if i < j - 1 and words_before[j] - words_before[i] > max_words:
                break
            stay = stay_before[j] - stay_before[i + 1]
            for k, score in enumerate(best[i]):
                if score == -math.inf:
                    continue
                if j == n:
                    if score + stay > end_score:
                        end_score, end_from = score + stay, (i, k)
                    continue
                c = chunk_of[j]
                new_k, extra = 0, 0.0
                if c >= 0:
                    start_k = k if chunk_of[i] == c else 0
                    new_k, extra = add_cut(start_k, c) if counted[j] else (start_k, 0.0)
                total = score + stay + cut_gain[j] - extra
                if total > best[j][new_k]:
                    best[j][new_k], back[j][new_k] = total, (i, k)
    cuts: list[int] = []
    i, k = end_from
    while i > 0:
        cuts.append(i)
        i, k = back[i][k]  # type: ignore[misc]
    return DPResult(sorted(cuts), end_score)
