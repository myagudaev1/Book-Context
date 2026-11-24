"""reports/metrics.md: per-book rows, a total row and the cost per 100k words."""

from backend.metrics import load_books, metrics_markdown
from backend.tests.test_validate_book import make_book


def _book(title: str, words: int, cost: float):
    book = make_book()
    stats = book.stats.model_copy(
        update={"cost_usd": cost, "tokens_in": 100, "tokens_out": 10,
                "seconds_by_stage": {"extracting": 10.0, "trailer": 5.0}}
    )
    meta = book.meta.model_copy(update={"title": title, "word_count": words})
    return book.model_copy(update={"stats": stats, "meta": meta})


def test_metrics_rows_totals_and_cost_per_100k_words():
    text = metrics_markdown([_book("Alpha", 50_000, 0.30), _book("Beta", 150_000, 0.50)])
    assert "| Alpha | narrative_fiction | 50,000 |" in text
    assert "| **Total** | | **200,000** |" in text
    assert "**$0.8000**" in text
    assert "Average cost per 100k words: $0.40" in text  # 0.80 / 200k * 100k
    assert "| 100% | 0% | 0% | 0% |" in text  # all six factory segments are scenes


def test_metrics_with_no_books():
    assert "No analysed books" in metrics_markdown([])


def test_load_books_reads_current_prompt_versions_only(tmp_path):
    from backend.config import prompts_hash

    book = _book("Alpha", 1000, 0.1)
    (tmp_path / f"{'a' * 64}_{prompts_hash()}.json").write_text(book.model_dump_json())
    (tmp_path / f"{'b' * 64}_00000000.json").write_text(book.model_dump_json())
    (tmp_path / f"{'c' * 64}_{prompts_hash()}.json").write_text("{}")  # older schema: skipped
    assert [b.meta.title for b in load_books(tmp_path)] == ["Alpha"]
