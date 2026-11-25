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
