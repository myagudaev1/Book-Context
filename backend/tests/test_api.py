"""API tests with FastAPI's TestClient. The pipeline is mocked: no ingest
beyond the upload pre-check, no model calls."""

import asyncio
import hashlib
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from backend import api
from backend.pipeline import run as pipeline
from backend.schemas import Shot, Trailer
from backend.tests.test_drm import ADOBE_ENCRYPTION, make_epub_zip
from backend.tests.test_validate_book import make_book, shots

STORY = b"Anna walked to the mill. The wheel turned.\n\nBoris waited by the river. The water was cold."
STAGES = ["ingesting", "profiling", "extracting", "merging", "storylines", "trailer"]
# Five paragraphs of three sentences each, for the text endpoint.
SENTENCES = {
    f"P{p:04d}.S{s}": {"text": f"Paragraph {p} sentence {s}.", "chapter": 1}
    for p in range(1, 6)
    for s in range(1, 4)
}


def save_book(book_id: str, book=None) -> None:
    pipeline.write_atomic(pipeline.book_path(book_id), (book or make_book()).model_dump_json())
    pipeline.write_atomic(pipeline.sentences_path(book_id), json.dumps(SENTENCES))


class FakePipeline:
    """Stands in for run_book. With `gated`, each stage waits for `step()`."""

    def __init__(self, gated: bool = False) -> None:
        self.gated = gated
        self.gate = threading.Semaphore(0)
        self.calls: list[dict] = []

    def step(self) -> None:
        self.gate.release()

    async def __call__(self, path, on_progress=None, profile_override=None):
        self.calls.append({"path": path, "profile": profile_override})
        for stage in STAGES:
            on_progress(stage, 0.0, stage)
            while self.gated and not self.gate.acquire(blocking=False):
                await asyncio.sleep(0.005)
        book = make_book()
        if profile_override:
            book = book.model_copy(
                update={"profile": book.profile.model_copy(update={"profile": profile_override, "overridden": True})}
            )
        save_book(pipeline.file_sha256(path), book)
        on_progress("done", 1.0, "Done")
        return book


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(api, "BOOKS_DIR", tmp_path / "books")
    monkeypatch.setattr(api, "JOBS", {})
    fake = FakePipeline()
    monkeypatch.setattr(pipeline, "run_book", fake)
    with TestClient(api.app) as test_client:
        test_client.fake = fake
        yield test_client


def upload(client, data=STORY, name="a_short_story.txt"):
    return client.post("/books", files={"file": (name, data, "text/plain")})


def wait_for(client, book_id, stage, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.get(f"/books/{book_id}/status").json()
        if status["stage"] == stage:
            return status
        time.sleep(0.01)
    raise AssertionError(f"never reached {stage}; last status {status}")


# ---------- upload and status ----------


def test_upload_runs_the_pipeline_and_the_book_can_be_fetched(client):
    response = upload(client)
    assert response.status_code == 200
    body = response.json()
    assert body["book_id"] == hashlib.sha256(STORY).hexdigest() and body["cached"] is False
    wait_for(client, body["book_id"], "done")
    book = client.get(f"/books/{body['book_id']}").json()
    assert book["meta"]["title"] == "T"
    assert "warnings" in book and "warnings" in book["trailer"]
    assert client.fake.calls[0]["path"].name == "a_short_story.txt"  # original name kept for the title


def test_status_moves_through_every_stage_in_order(client):
    client.fake.gated = True
    book_id = upload(client).json()["book_id"]
    seen = []
    for stage in STAGES:
        status = wait_for(client, book_id, stage)
        seen.append(status)
        client.fake.step()
    done = wait_for(client, book_id, "done")
    assert [s["stage"] for s in seen] == STAGES
    progress = [s["progress"] for s in seen] + [done["progress"]]
    assert progress == sorted(progress) and progress[-1] == 1.0


def test_book_is_not_ready_while_running(client):
    client.fake.gated = True
    book_id = upload(client).json()["book_id"]
    wait_for(client, book_id, "ingesting")
    response = client.get(f"/books/{book_id}")
    assert response.status_code == 409 and response.json()["error"]["code"] == "book_not_ready"
    for _ in STAGES:
        client.fake.step()
    wait_for(client, book_id, "done")


def test_cached_book_returns_immediately_without_a_job(client):
    book_id = hashlib.sha256(STORY).hexdigest()
    save_book(book_id)
    body = upload(client).json()
    assert body == {"book_id": book_id, "cached": True, "stage": "done"}
    assert client.fake.calls == []
    assert client.get(f"/books/{book_id}/status").json()["stage"] == "done"


def test_list_books_shows_cached_books(client):
    save_book("a" * 64)
    books = client.get("/books").json()
    assert [(b["book_id"], b["title"]) for b in books] == [("a" * 64, "T")]


def test_pipeline_failure_is_reported_in_status(client, monkeypatch):
    async def failing(path, on_progress=None, profile_override=None):
        on_progress("ingesting", 0.0, "Reading")
        raise pipeline.PipelineError("No contexts could be extracted from this book.")

    monkeypatch.setattr(pipeline, "run_book", failing)
    book_id = upload(client).json()["book_id"]
    status = wait_for(client, book_id, "error")
    assert status["message"] == "No contexts could be extracted from this book."


# ---------- upload errors ----------


def test_drm_protected_epub_is_rejected_at_upload(client, tmp_path):
    path = tmp_path / "locked.epub"
    make_epub_zip(path, {"META-INF/encryption.xml": ADOBE_ENCRYPTION})
    response = client.post("/books", files={"file": ("locked.epub", path.read_bytes(), "application/epub+zip")})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "drm_protected" and "DRM" in error["message"]
    assert client.fake.calls == []
    assert not any((tmp_path / "uploads").glob("*/*"))  # nothing kept


def test_unsupported_file_type(client):
    response = upload(client, b"%PDF-1.7", name="book.pdf")
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_file_type"


def test_empty_book(client):
    response = upload(client, b"   \n\n ", name="empty.txt")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_book"


def test_unknown_ids_are_clear_json_errors(client):
    unknown = "b" * 64
    assert client.get(f"/books/{unknown}/status").json()["error"]["code"] == "job_not_found"
    response = client.get(f"/books/{unknown}")
    assert response.status_code == 404 and response.json()["error"]["code"] == "book_not_found"
    assert client.get("/books/not-a-hash").json()["error"]["code"] == "book_not_found"


# ---------- text range ----------


def test_text_range_adds_one_paragraph_of_context_each_side(client):
    book_id = "c" * 64
    save_book(book_id)
    body = client.get(f"/books/{book_id}/text", params={"from": "P0002.S2", "to": "P0003.S1"}).json()
    ids = [s["id"] for s in body["sentences"]]
    # P0001 before, P0002 and P0003 whole, P0004 after; P0005 not shown
    assert ids[0] == "P0001.S1" and ids[-1] == "P0004.S3" and len(ids) == 12
    inside = [s["id"] for s in body["sentences"] if s["in_range"]]
    assert inside == ["P0002.S2", "P0002.S3", "P0003.S1"]
    assert body["sentences"][0]["text"] == "Paragraph 1 sentence 1."


def test_text_range_at_the_start_of_the_book(client):
    book_id = "c" * 64
    save_book(book_id)
    body = client.get(f"/books/{book_id}/text", params={"from": "P0001.S1", "to": "P0001.S1"}).json()
    assert [s["paragraph"] for s in body["sentences"]][-1] == "P0002"
    assert sum(s["in_range"] for s in body["sentences"]) == 1


def test_text_range_errors(client):
    book_id = "c" * 64
    save_book(book_id)
    reversed_range = client.get(f"/books/{book_id}/text", params={"from": "P0003.S1", "to": "P0002.S1"})
    assert reversed_range.status_code == 400 and reversed_range.json()["error"]["code"] == "bad_range"
    unknown = client.get(f"/books/{book_id}/text", params={"from": "P0099.S1", "to": "P0099.S2"})
    assert unknown.json()["error"]["code"] == "bad_range"
    malformed = client.get(f"/books/{book_id}/text", params={"from": "x", "to": "y"})
    assert malformed.status_code == 422 and malformed.json()["error"]["code"] == "invalid_request"


# ---------- profile override and trailer ----------


def test_profile_override_reruns_the_book_with_the_new_profile(client):
    book_id = upload(client).json()["book_id"]
    wait_for(client, book_id, "done")
    response = client.put(f"/books/{book_id}/profile", json={"profile": "memoir"})
    assert response.status_code == 200
    wait_for(client, book_id, "done")
    assert client.fake.calls[-1]["profile"] == "memoir"
    profile = client.get(f"/books/{book_id}").json()["profile"]
    assert profile["profile"] == "memoir" and profile["overridden"] is True


def test_profile_override_rejects_unknown_profiles(client):
    book_id = "c" * 64
    save_book(book_id)
    response = client.put(f"/books/{book_id}/profile", json={"profile": "cookbook"})
    assert response.status_code == 422 and response.json()["error"]["code"] == "invalid_request"


def test_trailer_regeneration_updates_the_trailer_and_its_warnings(client, monkeypatch):
    """The cached trailer is fine; the new one is too short, so it is saved
    with a trailer warning instead of failing."""
    book_id = "c" * 64
    save_book(book_id)
    pipeline.write_atomic(
        pipeline.sentences_path(book_id), json.dumps({f"P{n:04d}.S1": {"text": "x"} for n in range(1, 21)})
    )
    calls = []

    async def fake_make_trailer(meta, profile, characters, storylines, segments, texts=None):
        calls.append(len(segments))
        return Trailer(logline="New logline", shots=shots(words=40), selected_segment_ids=["s1"],
                       warnings=["The voiceover has 40 words in total; it must have 70 to 80."])

    monkeypatch.setattr(pipeline, "make_trailer", fake_make_trailer)
    response = client.post(f"/books/{book_id}/trailer")
    assert response.status_code == 200
    body = response.json()
    assert calls == [6]
    assert body["trailer"]["logline"] == "New logline"
    assert any("40 words" in w for w in body["trailer"]["warnings"])
    assert any(w.startswith("check: trailer needs review") for w in body["warnings"])
    saved = client.get(f"/books/{book_id}").json()
    assert saved["trailer"]["logline"] == "New logline"
    assert isinstance(Shot.model_validate(saved["trailer"]["shots"][0]), Shot)


def test_trailer_regeneration_needs_an_analysed_book(client):
    response = client.post(f"/books/{'d' * 64}/trailer")
    assert response.status_code == 404 and response.json()["error"]["code"] == "book_not_found"


def test_cors_allows_the_vite_dev_server(client):
    response = client.options(
        "/books", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"}
    )
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
