"""reports/engine_comparison.md: engine `claude` against `gemini_hybrid`, per book.

Reads the cached book.json of both engines for each book (no model calls, no
book text) and reports time and cost per stage, calls by provider, counts,
quote match rate, fallbacks, storyline stretches and how far the two engines
agree on the labels. Segments are matched by sentence overlap (mutual best
match, overlap / union >= 0.5), as in reports/checks.md. The same agreement
figures are computed for two runs of one engine (run-to-run stability).
"""

import json
from collections import Counter
from pathlib import Path

from backend.pipeline.storylines import storyline_stretches
from backend.schemas import Book, BookSegment

MATCH_IOU = 0.5
TIME_STAGES = ("ingesting", "profiling", "extracting", "labelling", "merging", "storylines", "trailer")
DECISION_STAGES_NOTE = "Decision calls are the `label`, `merge`, `storylines`, `profile`, `front_matter` and `trailer_*` stages of the hybrid engine."
Span = tuple[float, float]


def spans(book: Book, order: dict[str, int] | None) -> dict[str, Span]:
    """Real segment id -> comparable interval: sentence indexes when both
    books share one sentence numbering, word-offset positions otherwise."""
    out = {}
    for s in book.segments:
        if s.synthetic:
            continue
        if order is not None:
            out[s.id] = (order[s.start], order[s.end] + 1)
        else:
            out[s.id] = (s.position_start, s.position_end)
    return out


def match_segments(a: dict[str, Span], b: dict[str, Span]) -> list[tuple[str, str]]:
    """Mutual best matches with intersection over union of at least 0.5."""

    def iou(x: Span, y: Span) -> float:
        inter = min(x[1], y[1]) - max(x[0], y[0])
        union = max(x[1], y[1]) - min(x[0], y[0])
        return inter / union if inter > 0 and union > 0 else 0.0

    best_a = {i: max(b, key=lambda j: iou(a[i], b[j]), default=None) for i in a}
    best_b = {j: max(a, key=lambda i: iou(a[i], b[j]), default=None) for j in b}
    return [
        (i, j) for i, j in best_a.items()
        if j is not None and best_b[j] == i and iou(a[i], b[j]) >= MATCH_IOU
    ]


def agreement(a: Book, b: Book, order: dict[str, int] | None) -> dict[str, float | int]:
    """Label agreement between two results of the same book."""
    spans_a, spans_b = spans(a, order), spans(b, order)
    pairs = match_segments(spans_a, spans_b)
    seg_a: dict[str, BookSegment] = {s.id: s for s in a.segments}
    seg_b: dict[str, BookSegment] = {s.id: s for s in b.segments}
    result: dict[str, float | int] = {
        "segments_a": len(spans_a),
        "segments_b": len(spans_b),
        "matched": len(pairs),
        "identical_ranges": sum(1 for i, j in pairs if spans_a[i] == spans_b[j]),
    }
    if not pairs:
        return result
    n = len(pairs)

    def share(same) -> float:
        return round(100 * sum(1 for i, j in pairs if same(seg_a[i], seg_b[j])) / n, 1)

    def diffs(value) -> list[int]:
        return [abs(value(seg_a[i]) - value(seg_b[j])) for i, j in pairs]

    intensity = diffs(lambda s: s.emotional_level.intensity)
    valence = diffs(lambda s: s.emotional_level.valence)
    result.update(
        intensity_mean_diff=round(sum(intensity) / n, 2),
        intensity_within_1=round(100 * sum(d <= 1 for d in intensity) / n, 1),
        valence_mean_diff=round(sum(valence) / n, 2),
        valence_within_1=round(100 * sum(d <= 1 for d in valence) / n, 1),
        dominant_emotion_same=share(lambda x, y: x.emotional_level.dominant_emotion == y.emotional_level.dominant_emotion),
        reader_feeling_same=share(lambda x, y: x.reader_feeling.primary == y.reader_feeling.primary),
        reader_feeling_overlap=share(
            lambda x, y: bool(
                {x.reader_feeling.primary, x.reader_feeling.secondary} - {None}
                & {y.reader_feeling.primary, y.reader_feeling.secondary} - {None}
            )
        ),
        narrative_mode_same=share(lambda x, y: x.narrative_mode == y.narrative_mode),
        kind_same=share(lambda x, y: x.kind == y.kind),
    )
    # The same figure on segments with identical boundaries only: what is left
    # when boundary differences are taken out.
    identical = [(i, j) for i, j in pairs if spans_a[i] == spans_b[j]]
    if identical:
        same = sum(1 for i, j in identical if seg_a[i].reader_feeling.primary == seg_b[j].reader_feeling.primary)
        result["reader_feeling_same_identical"] = round(100 * same / len(identical), 1)
    return result


def shared_order(sentences_a: Path, sentences_b: Path) -> dict[str, int] | None:
    """Sentence id -> index when both results number the same sentences the same way."""
    if not (sentences_a.exists() and sentences_b.exists()):
        return None
    a = json.loads(sentences_a.read_text(encoding="utf-8"))
    b = json.loads(sentences_b.read_text(encoding="utf-8"))
    if list(a) != list(b):
        return None
    return {sid: n for n, sid in enumerate(a)}


def stage_costs_from_log(book: Book, log_path: Path) -> tuple[dict[str, float], dict[str, int]] | None:
    """Cost and calls per log stage for a result saved before book.json kept
    them: the run is the stretch of the call log whose token totals equal the
    book's. None if there is no such stretch (for example the trailer was
    regenerated later, or the log was rotated)."""
    if not log_path.exists():
        return None
    rows = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    rows = [r for r in rows if not r.get("error")]
    target_in, target_out = book.stats.tokens_in, book.stats.tokens_out
    for start in range(len(rows)):
        total_in = total_out = 0
        for end in range(start, len(rows)):
            total_in += rows[end].get("input_tokens") or 0
            total_out += rows[end].get("output_tokens") or 0
            if total_in > target_in or total_out > target_out:
                break
            if (total_in, total_out) == (target_in, target_out):
                cost: Counter = Counter()
                calls: Counter = Counter()
                for row in rows[start : end + 1]:
                    cost[row["stage"]] += row.get("cost_usd") or 0.0
                    calls[row["stage"]] += 1
                if abs(sum(cost.values()) - book.stats.cost_usd) <= 0.001:
                    return {k: round(v, 5) for k, v in cost.items()}, dict(calls)
    return None


def _stage_numbers(book: Book, log_path: Path) -> tuple[dict[str, float], dict[str, int], str]:
    if book.stats.calls_by_stage:
        return book.stats.cost_by_stage, book.stats.calls_by_stage, "book.json"
    found = stage_costs_from_log(book, log_path)
    if found:
        return found[0], found[1], "call log"
    return {}, {}, "not recorded"


def _fmt(value, digits: int = 1, unit: str = "") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}{unit}"
    return f"{value}{unit}"


def book_section(claude: Book, hybrid: Book, order: dict[str, int] | None, log_path: Path) -> list[str]:
    lines = [f"## {hybrid.meta.title}", ""]
    seconds_c, seconds_h = claude.stats.seconds_by_stage, hybrid.stats.seconds_by_stage
    total_c, total_h = sum(seconds_c.values()), sum(seconds_h.values())
    lines += [
        f"Profile: claude `{claude.profile.profile}` ({claude.profile.genre}), "
        f"hybrid `{hybrid.profile.profile}` ({hybrid.profile.genre}). {hybrid.meta.word_count:,} words.",
        "",
        "| | claude | gemini_hybrid |",
        "|---|---:|---:|",
        f"| Total time | {total_c:.0f} s | {total_h:.0f} s |",
        f"| Total cost | ${claude.stats.cost_usd:.4f} | ${hybrid.stats.cost_usd:.4f} |",
        f"| Tokens in / out | {claude.stats.tokens_in:,} / {claude.stats.tokens_out:,} | "
        f"{hybrid.stats.tokens_in:,} / {hybrid.stats.tokens_out:,} |",
    ]
    cost_c, calls_c, source_c = _stage_numbers(claude, log_path)
    cost_h, calls_h, source_h = _stage_numbers(hybrid, log_path)
    decision_h = hybrid.stats.decision_calls
    lines += [
        f"| Calls to Anthropic | {_fmt(sum(calls_c.values()) if calls_c else None)} | "
        f"{_fmt(hybrid.stats.calls - decision_h if hybrid.stats.calls else None)} |",
        f"| Calls to Google (Decision) | 0 | {decision_h} |",
    ]
    real_c = [s for s in claude.segments if not s.synthetic]
    real_h = [s for s in hybrid.segments if not s.synthetic]
    lines += [
        f"| Segments (without frames) | {len(real_c)} | {len(real_h)} |",
        f"| Frames | {len(claude.segments) - len(real_c)} | {len(hybrid.segments) - len(real_h)} |",
        f"| Storylines | {len(claude.storylines)} | {len(hybrid.storylines)} |",
        f"| Characters | {len(claude.characters)} | {len(hybrid.characters)} |",
        f"| Quote match rate | {claude.stats.quote_match_rate:.1%} | {hybrid.stats.quote_match_rate:.1%} |",
        f"| Failed chunks | {len(claude.stats.failed_chunks)} | {len(hybrid.stats.failed_chunks)} |",
        f"| Fallbacks to Claude | n/a | {sum(hybrid.stats.fallbacks.values())} "
        f"{dict(hybrid.stats.fallbacks) if hybrid.stats.fallbacks else ''} |",
        f"| Unlabelled segments | n/a | {hybrid.stats.unlabelled_segments} |",
        f"| Trailer warnings | {len(claude.trailer.warnings)} | {len(hybrid.trailer.warnings)} |",
        "",
        "Time per pipeline stage (seconds):",
        "",
        "| Stage | claude | gemini_hybrid |",
        "|---|---:|---:|",
    ]
    for name in TIME_STAGES:
        if name in seconds_c or name in seconds_h:
            lines.append(f"| {name} | {_fmt(seconds_c.get(name))} | {_fmt(seconds_h.get(name))} |")
    for name, value in hybrid.stats.background_seconds.items():
        lines.append(f"| {name} (in the background, not in the total) | n/a | {_fmt(value)} |")
    lines += [
        "",
        f"Cost and calls per call-log stage (claude from: {source_c}; hybrid from: {source_h}):",
        "",
        "| Stage | claude cost | claude calls | hybrid cost | hybrid calls |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in sorted({*cost_c, *cost_h}, key=lambda k: -(cost_c.get(k, 0) + cost_h.get(k, 0))):
        lines.append(
            f"| {name} | {_fmt(cost_c.get(name), 4, '') if name in cost_c else '-'} | {calls_c.get(name, '-')} | "
            f"{_fmt(cost_h.get(name), 4, '') if name in cost_h else '-'} | {calls_h.get(name, '-')} |"
        )
    if not cost_c:
        lines.append("| (claude per-stage numbers were not recorded for this run) | | | | |")

    stretch_c, stretch_h = storyline_stretches(claude.segments), storyline_stretches(hybrid.segments)

    def stretch_line(stretches: dict[str, int], book: Book) -> str:
        if not stretches:
            return "none"
        mean = sum(stretches.values()) / len(stretches)
        single = sum(1 for v in stretches.values() if v == 1)
        return f"{mean:.1f} per storyline on average, {single} of {len(book.storylines)} storylines in one stretch"

    lines += [
        "",
        "Storyline stretches (1 everywhere means one thread per act, the staircase):",
        "",
        f"- claude: {stretch_line(stretch_c, claude)}",
        f"- gemini_hybrid: {stretch_line(stretch_h, hybrid)}",
        "",
        "Agreement between the engines"
        + (" (segments matched by sentence overlap):" if order is not None else
           " (segments matched by position overlap, because the two results number sentences differently):"),
        "",
        *agreement_table(agreement(claude, hybrid, order), "claude", "gemini_hybrid"),
        "",
    ]
    return lines


def agreement_table(result: dict[str, float | int], name_a: str, name_b: str) -> list[str]:
    lines = [
        "| Measure | Value |",
        "|---|---:|",
        f"| Segments in {name_a} / {name_b} | {result['segments_a']} / {result['segments_b']} |",
        f"| Matched pairs (identical ranges) | {result['matched']} ({result['identical_ranges']}) |",
    ]
    if result["matched"]:
        lines += [
            f"| Intensity: mean difference | {result['intensity_mean_diff']} |",
            f"| Intensity: within 1 point | {result['intensity_within_1']}% |",
            f"| Valence: mean difference | {result['valence_mean_diff']} |",
            f"| Valence: within 1 point | {result['valence_within_1']}% |",
            f"| Dominant emotion: same | {result['dominant_emotion_same']}% |",
            f"| Reader feeling (primary): same | {result['reader_feeling_same']}% |",
            f"| Reader feeling (primary): same, identical ranges only | "
            f"{_fmt(result.get('reader_feeling_same_identical'), 1, '%')} |",
            f"| Reader feeling: primary or secondary shared | {result['reader_feeling_overlap']}% |",
            f"| Narrative mode: same | {result['narrative_mode_same']}% |",
            f"| Kind: same | {result['kind_same']}% |",
        ]
    return lines


def summary_table(rows: list[tuple[Book, Book, dict]]) -> list[str]:
    lines = [
        "## Summary",
        "",
        "| Book | Time claude | Time hybrid | Cost claude | Cost hybrid | Quote match claude | Quote match hybrid | "
        "Reader feeling same | Fallbacks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for claude, hybrid, agree in rows:
        lines.append(
            f"| {hybrid.meta.title} | {sum(claude.stats.seconds_by_stage.values()):.0f} s | "
            f"{sum(hybrid.stats.seconds_by_stage.values()):.0f} s | ${claude.stats.cost_usd:.3f} | "
            f"${hybrid.stats.cost_usd:.3f} | {claude.stats.quote_match_rate:.0%} | "
            f"{hybrid.stats.quote_match_rate:.0%} | {_fmt(agree.get('reader_feeling_same'), 1, '%')} | "
            f"{sum(hybrid.stats.fallbacks.values())} |"
        )
    return [*lines, ""]


def stability_section(title: str, first: Book, second: Book, order: dict[str, int] | None) -> list[str]:
    return [
        f"## Run-to-run stability: {title}",
        "",
        f"Two runs of the same book with engine `{second.versions.engine}`, the second with the cache read skipped. "
        "Segment boundaries come from Haiku at temperature 1, so they differ between runs; "
        "labels are compared on the matched segments.",
        "",
        *agreement_table(agreement(first, second, order), "run 1", "run 2"),
        "",
    ]
