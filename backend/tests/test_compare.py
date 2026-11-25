"""Engine comparison: segment matching, agreement figures, the report."""

import json

from backend import compare as cmp
from backend.schemas import Book, BookMeta, BookProfile, BookStats, BookVersions, EmotionalLevel, ReaderFeeling, Trailer
from backend.tests.factories import segment


def book(segments, engine="claude", **stats) -> Book:
    return Book(
        meta=BookMeta(title="A Book", language="en", word_count=1000),
        profile=BookProfile(profile="narrative_fiction", genre="drama", pov="third_person", confidence=0.9),
        characters=[], segments=segments, storylines=[], arc=[],
        trailer=Trailer(logline="x", shots=[]),
        stats=BookStats(segments=len(segments), nested_segments=0, quote_match_rate=1.0,
                        seconds_by_stage={"extracting": 10.0, "trailer": 5.0}, **stats),
        versions=BookVersions(prompt_versions={}, models={}, engine=engine),
    )


def seg(sid, start, end, intensity=5, valence=0, dominant="fear", reader="suspense", secondary=None, **fields):
    return segment(
        sid, start, end, intensity,
        emotional_level=EmotionalLevel(intensity=intensity, valence=valence, dominant_emotion=dominant),
        reader_feeling=ReaderFeeling(primary=reader, secondary=secondary, why="x"),
        **fields,
    )


def test_matching_is_mutual_best_with_iou_at_least_half():
    a = {"a1": (0, 10), "a2": (10, 20), "a3": (20, 40)}
    b = {"b1": (0, 9), "b2": (9, 14), "b3": (14, 20), "b4": (20, 26), "b5": (26, 40)}
    assert cmp.match_segments(a, b) == [("a1", "b1"), ("a2", "b3"), ("a3", "b5")]
    assert cmp.match_segments(a, {}) == []


def test_agreement_figures():
    first = book([
        seg("x1", 0.0, 0.25, intensity=5, valence=-2),
        seg("x2", 0.25, 0.5, intensity=7, valence=-3, reader="fear", secondary="sadness"),
        seg("x3", 0.5, 0.75, intensity=3, dominant="joy"),
        seg("x4", 0.75, 1.0),
    ])
    second = book([
        seg("y1", 0.0, 0.25, intensity=6, valence=-2),  # within 1
        seg("y2", 0.25, 0.5, intensity=4, valence=0, reader="sadness"),  # 3 apart; reader differs but overlaps
        seg("y3", 0.5, 0.74, intensity=3, dominant="trust", reader="curiosity"),
        seg("y4", 0.75, 0.8), seg("y5", 0.8, 1.0),  # x4 has no match with IoU >= 0.5 ... y5 has 0.8
    ])
    result = cmp.agreement(first, second, None)
    assert (result["segments_a"], result["segments_b"], result["matched"]) == (4, 5, 4)
    assert result["identical_ranges"] == 2
    assert result["intensity_mean_diff"] == 1.0 and result["intensity_within_1"] == 75.0
    assert result["valence_within_1"] == 75.0
    assert result["dominant_emotion_same"] == 75.0
    assert result["reader_feeling_same"] == 50.0 and result["reader_feeling_overlap"] == 75.0


def test_sentence_order_is_used_when_both_results_share_it(tmp_path):
    a, b = tmp_path / "a_sentences.json", tmp_path / "b_sentences.json"
    a.write_text(json.dumps({"P1.S1": {}, "P1.S2": {}, "P2.S1": {}}))
    b.write_text(json.dumps({"P1.S1": {}, "P1.S2": {}, "P2.S1": {}}))
    order = cmp.shared_order(a, b)
    assert order == {"P1.S1": 0, "P1.S2": 1, "P2.S1": 2}
    first = book([seg("x1", 0, 1).model_copy(update={"start": "P1.S1", "end": "P1.S2"})])
    second = book([seg("y1", 0, 1).model_copy(update={"start": "P1.S1", "end": "P2.S1"})])
    assert cmp.spans(first, order) == {"x1": (0, 2)}
    assert cmp.agreement(first, second, order)["matched"] == 1
    b.write_text(json.dumps({"P1.S1": {}, "P1.S2": {}}))
    assert cmp.shared_order(a, b) is None  # numbered differently: positions are used instead


def test_stage_costs_are_found_in_the_call_log_by_token_totals(tmp_path):
    log = tmp_path / "calls.jsonl"
    rows = [
        {"stage": "extract", "input_tokens": 50, "output_tokens": 5, "cost_usd": 0.5, "error": None},
        {"stage": "extract", "input_tokens": 100, "output_tokens": 10, "cost_usd": 0.01, "error": None},
        {"stage": "extract", "input_tokens": 0, "output_tokens": 0, "cost_usd": None, "error": "Timeout"},
        {"stage": "merge", "input_tokens": 30, "output_tokens": 20, "cost_usd": 0.02, "error": None},
        {"stage": "trailer", "input_tokens": 7, "output_tokens": 7, "cost_usd": 0.9, "error": None},
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows))
    run = book([seg("x1", 0, 1)], tokens_in=130, tokens_out=30, cost_usd=0.03)
    assert cmp.stage_costs_from_log(run, log) == ({"extract": 0.01, "merge": 0.02}, {"extract": 1, "merge": 1})
    other = book([seg("x1", 0, 1)], tokens_in=131, tokens_out=30, cost_usd=0.03)
    assert cmp.stage_costs_from_log(other, log) is None


def test_report_sections_have_no_em_dashes_and_show_both_engines(tmp_path):
    claude = book([seg("x1", 0, 0.5), seg("x2", 0.5, 1)], cost_usd=0.28)
    hybrid = book([seg("y1", 0, 0.5), seg("y2", 0.5, 1)], engine="gemini_hybrid", cost_usd=0.1, calls=30,
                  decision_calls=20, cost_by_stage={"label": 0.01, "extract": 0.05},
                  calls_by_stage={"label": 20, "extract": 10}, fallbacks={"label": 1})
    text = "\n".join(
        cmp.summary_table([(claude, hybrid, cmp.agreement(claude, hybrid, None))])
        + cmp.book_section(claude, hybrid, None, tmp_path / "missing.jsonl")
        + cmp.stability_section("A Book", hybrid, hybrid, None)
    )
    assert "| Total cost | $0.2800 | $0.1000 |" in text
    assert "| Calls to Google (Decision) | 0 | 20 |" in text
    assert "| label | - | - | 0.0100 | 20 |" in text
    assert "Reader feeling (primary): same | 100.0%" in text
    assert "Run-to-run stability" in text and "—" not in text


def test_cli_engine_flag_and_no_cache_guard(tmp_path, capsys):
    from backend import cli
    from backend.config import active_engine

    seen = {}

    def fake_dispatch(args):
        seen.update(engine=active_engine(), command=args.command)
        return 0

    original = cli._dispatch
    cli._dispatch = fake_dispatch
    try:
        assert cli.main(["revalidate", "--engine", "gemini_hybrid"]) == 0
        assert seen == {"engine": "gemini_hybrid", "command": "revalidate"}
        # Without --engine the CLI uses config.yaml (gemini_hybrid on this branch), not the test pin.
        assert cli.main(["stats"]) == 0 and seen["engine"] == "gemini_hybrid"
    finally:
        cli._dispatch = original
    # --no-cache with the claude engine would overwrite the demo results: refused before any work.
    book = tmp_path / "story.txt"
    book.write_text("A story.", encoding="utf-8")
    assert cli.main(["run", str(book), "--no-cache", "--engine", "claude"]) == 1
    assert "only allowed with --engine gemini_hybrid" in capsys.readouterr().err
