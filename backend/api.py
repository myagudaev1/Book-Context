"""FastAPI app (spec section 7).

    uvicorn backend.api:app --reload --port 8000

Analysis runs as a background asyncio task per book, tracked in an in-memory
job table (lost on restart; finished books stay in backend/cache). Uploaded
files are kept in backend/uploads/{sha256}/ under their original name, since a
TXT book's title can come from its file name; a profile override re-reads
the file from there, or from books/ for books analysed with the CLI.

Every error is JSON: {"error": {"code": "...", "message": "..."}}.
"""

import asyncio
import hashlib
import importlib
import json
import logging
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.config import ROOT, prompts_hash
from backend.ingest import READERS, DRMError, IngestError, UnsupportedFileError
from backend.llm import LLMError
from backend.pipeline import run as pipeline
from backend.pipeline import words as context_words
from backend.schemas import Book, ProfileName

UPLOAD_DIR = ROOT / "backend" / "uploads"
BOOKS_DIR = ROOT / "books"
CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
# Overall progress: each stage fills its own share of the bar.
STAGE_SPAN = {
    "queued": (0.0, 0.0),
    "ingesting": (0.0, 0.05),
    "profiling": (0.05, 0.1),
    "extracting": (0.1, 0.75),
    "merging": (0.75, 0.82),
    "storylines": (0.82, 0.9),
    "trailer": (0.9, 1.0),
    "done": (1.0, 1.0),
    "error": (1.0, 1.0),
}

log = logging.getLogger("backend.api")


@asynccontextmanager
async def _lifespan(app: FastAPI):
    # LiteLLM takes seconds to import; doing it lazily inside the first job
    # would freeze the event loop (and the status polls) for that long.
    await asyncio.to_thread(importlib.import_module, "litellm")
    yield


app = FastAPI(title="Book Context Analyzer", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"]
)


# ---------- errors ----------


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@app.exception_handler(ApiError)
async def _api_error(request: Request, err: ApiError) -> JSONResponse:
    return _error(err.status, err.code, err.message)


@app.exception_handler(RequestValidationError)
async def _invalid_request(request: Request, err: RequestValidationError) -> JSONResponse:
    first = err.errors()[0] if err.errors() else {}
    where = ".".join(str(p) for p in first.get("loc", []) if p != "body")
    return _error(422, "invalid_request", f"{where}: {first.get('msg', 'invalid request')}".strip(": "))


@app.exception_handler(Exception)
async def _unexpected(request: Request, err: Exception) -> JSONResponse:
    log.exception("unhandled error")  # the traceback stays in the server log
    return _error(500, "internal_error", "Something went wrong on the server.")


# ---------- job table ----------


@dataclass
class Job:
    book_id: str
    stage: str = "queued"
    progress: float = 0.0  # overall, 0 to 1
    message: str = "Queued"
    task: asyncio.Task | None = field(default=None, repr=False)

    def update(self, stage: str, stage_progress: float, message: str) -> None:
        low, high = STAGE_SPAN.get(stage, (self.progress, self.progress))
        self.stage, self.message = stage, message
        self.progress = round(low + (high - low) * max(0.0, min(1.0, stage_progress)), 3)

    @property
    def running(self) -> bool:
        return self.stage not in ("done", "error")

    def status(self) -> dict:
        return {"book_id": self.book_id, "stage": self.stage, "progress": self.progress, "message": self.message}


JOBS: dict[str, Job] = {}


def _start_job(book_id: str, path: Path, profile: ProfileName | None = None) -> Job:
    job = Job(book_id)
    JOBS[book_id] = job

    async def work() -> None:
        try:
            await pipeline.run_book(path, job.update, profile_override=profile)
            job.update("done", 1.0, "Done")
        except (IngestError, pipeline.PipelineError, LLMError) as err:
            job.update("error", 1.0, str(err)[:300])
        except Exception:
            log.exception("pipeline failed for %s", book_id)
            job.update("error", 1.0, "The analysis failed unexpectedly. Check the server log.")

    job.task = asyncio.create_task(work())
    return job


def _require_idle(book_id: str) -> None:
    job = JOBS.get(book_id)
    if job is not None and job.running:
        raise ApiError(409, "job_running", f"This book is still being analysed ({job.stage}).")


# ---------- files ----------

SAFE_NAME = re.compile(r"[^\w .,'()&-]+")


def _safe_filename(name: str) -> str:
    """The upload's base name with odd characters removed (kept for the title)."""
    base = Path(name.replace("\\", "/")).name
    stem, suffix = Path(base).stem, Path(base).suffix.lower()
    stem = SAFE_NAME.sub("", stem).strip(" .")[:150] or "book"
    return stem + suffix


def _source_path(book_id: str) -> Path | None:
    """The original file: an upload, else a file in books/ with that hash."""
    folder = UPLOAD_DIR / book_id
    if folder.is_dir():
        files = [p for p in folder.iterdir() if p.is_file()]
        if files:
            return files[0]
    if BOOKS_DIR.is_dir():
        for path in BOOKS_DIR.iterdir():
            if path.is_file() and path.suffix.lower() in READERS and pipeline.file_sha256(path) == book_id:
                return path
    return None


def _precheck(path: Path) -> None:
    """Read the file without any model call, so a wrong, empty or
    DRM-protected file fails at upload instead of in the background."""
    try:
        raw = READERS[path.suffix.lower()](path)
    except DRMError as err:
        raise ApiError(422, "drm_protected", str(err)) from err
    except UnsupportedFileError as err:
        if path.stat().st_size == 0 or "empty" in str(err).lower():
            raise ApiError(422, "empty_book", str(err)) from err
        raise ApiError(422, "unreadable_file", str(err)) from err
    if not raw.paragraphs:
        raise ApiError(422, "empty_book", "No text found in this file. Image-based books are not supported.")


def _check_id(book_id: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", book_id):
        raise ApiError(404, "book_not_found", "No book with this id.")
    return book_id


def _cached_or_404(book_id: str):
    book = pipeline.load_cached(_check_id(book_id))
    if book is None:
        job = JOBS.get(book_id)
        if job is not None and job.running:
            raise ApiError(409, "book_not_ready", f"The book is still being analysed ({job.stage}).")
        raise ApiError(404, "book_not_found", "No analysed book with this id.")
    return book


# ---------- endpoints ----------


@app.post("/books")
async def upload_book(file: UploadFile = File(...)) -> dict:
    name = _safe_filename(file.filename or "")
    suffix = Path(name).suffix
    if suffix not in READERS:
        raise ApiError(
            415, "unsupported_file_type",
            f"Unsupported file type '{suffix or name}'. Upload a TXT or a DRM-free EPUB.",
        )
    data = await file.read()
    if not data.strip():
        raise ApiError(422, "empty_book", "This file is empty.")
    book_id = hashlib.sha256(data).hexdigest()

    if pipeline.load_cached(book_id) is not None:
        return {"book_id": book_id, "cached": True, "stage": "done"}
    job = JOBS.get(book_id)
    if job is not None and job.running:
        return {"book_id": book_id, "cached": False, "stage": job.stage}

    folder = UPLOAD_DIR / book_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if not path.exists():
        path.write_bytes(data)
    try:
        await asyncio.to_thread(_precheck, path)
    except ApiError:
        for leftover in folder.iterdir():
            leftover.unlink()
        folder.rmdir()
        raise
    job = _start_job(book_id, path)
    return {"book_id": book_id, "cached": False, "stage": job.stage}


@app.get("/books")
async def list_books() -> list[dict]:
    """Cached books for the current prompt versions (the demo picker)."""
    books = []
    for path in sorted(pipeline.CACHE_DIR.glob(f"*_{prompts_hash()}.json")):
        try:
            book = Book.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError:
            continue  # an older schema; it will be recomputed on upload
        books.append(
            {
                "book_id": path.stem.split("_")[0],
                "title": book.meta.title,
                "author": book.meta.author,
                "profile": book.profile.profile,
                "word_count": book.meta.word_count,
                "segments": len(book.segments),
                "warnings": len(book.warnings),
            }
        )
    return sorted(books, key=lambda b: b["title"].lower())


@app.get("/books/{book_id}/status")
async def book_status(book_id: str) -> dict:
    job = JOBS.get(_check_id(book_id))
    if job is not None:
        return job.status()
    if pipeline.book_path(book_id).exists():
        return {"book_id": book_id, "stage": "done", "progress": 1.0, "message": "Loaded from cache"}
    raise ApiError(404, "job_not_found", "No analysis job or cached result for this id.")


@app.get("/books/{book_id}")
async def get_book(book_id: str) -> dict:
    """The full book.json, including `warnings` and `trailer.warnings`."""
    return _cached_or_404(book_id).model_dump()


@app.get("/books/{book_id}/text")
async def get_text(
    book_id: str,
    start: str = Query(alias="from", pattern=r"^P\d+\.S\d+$"),
    end: str = Query(alias="to", pattern=r"^P\d+\.S\d+$"),
) -> dict:
    """The sentences from..to plus one whole paragraph of context on each
    side. The paragraphs holding `from` and `to` come back whole; every
    sentence says whether it is inside the range."""
    _cached_or_404(book_id)
    path = pipeline.sentences_path(book_id)
    if not path.exists():
        raise ApiError(404, "book_not_found", "The sentence file for this book is missing.")
    sentences, order, paragraphs = _sentences(str(path), path.stat().st_mtime_ns)
    if start not in order or end not in order:
        raise ApiError(400, "bad_range", "Unknown sentence id in from/to.")
    low, high = order[start], order[end]
    if low > high:
        raise ApiError(400, "bad_range", "`from` comes after `to`.")
    first_para = paragraphs.index(_paragraph(start))
    last_para = paragraphs.index(_paragraph(end))
    shown = set(paragraphs[max(0, first_para - 1) : last_para + 2])
    ids = list(order)
    rows = [
        {
            "id": sid,
            "paragraph": _paragraph(sid),
            "chapter": sentences[sid].get("chapter"),
            "text": sentences[sid]["text"],
            "in_range": low <= i <= high,
        }
        for i, sid in enumerate(ids)
        if _paragraph(sid) in shown
    ]
    return {"book_id": book_id, "from": start, "to": end, "sentences": rows}


def _paragraph(sentence_id: str) -> str:
    return sentence_id.split(".")[0]


@lru_cache(maxsize=8)
def _sentences(path: str, mtime_ns: int) -> tuple[dict, dict[str, int], list[str]]:
    """sentences.json (id -> text, chapter) plus reading-order index and
    paragraph list. `mtime_ns` is part of the cache key: a re-run rewrites the file."""
    sentences = json.loads(Path(path).read_text(encoding="utf-8"))
    order = {sid: i for i, sid in enumerate(sentences)}
    paragraphs = list(dict.fromkeys(_paragraph(sid) for sid in sentences))
    return sentences, order, paragraphs


@app.get("/books/{book_id}/segments/{segment_id}/words")
async def get_segment_words(book_id: str, segment_id: str) -> dict:
    """Title, one-sentence summary and reader "why" of one context. Books
    analysed with words lazy get them written on the first request (one Haiku
    call, then saved into the cache); every other request reads the cache."""
    _cached_or_404(book_id)
    if not re.fullmatch(r"[\w-]{1,40}", segment_id):
        raise ApiError(404, "segment_not_found", "No context with this id.")
    try:
        return {"book_id": book_id, **await context_words.segment_words(book_id, segment_id)}
    except context_words.SegmentNotFound as err:
        raise ApiError(404, "segment_not_found", "No context with this id.") from err
    except LLMError as err:
        raise ApiError(502, "llm_error", f"The model call failed: {str(err)[:200]}") from err
    except pipeline.PipelineError as err:
        raise ApiError(404, "book_not_found", str(err)) from err


class ProfileChange(BaseModel):
    profile: ProfileName


@app.put("/books/{book_id}/profile")
async def change_profile(book_id: str, change: ProfileChange) -> dict:
    """Re-run the analysis from extraction with the chosen profile."""
    _cached_or_404(book_id)
    _require_idle(book_id)
    path = await asyncio.to_thread(_source_path, book_id)
    if path is None:
        raise ApiError(404, "source_not_found", "The original file is gone; upload the book again.")
    job = _start_job(book_id, path, profile=change.profile)
    return {"book_id": book_id, "stage": job.stage, "profile": change.profile}


@app.post("/books/{book_id}/trailer")
async def new_trailer(book_id: str) -> dict:
    """Regenerate the trailer only; returns it with the updated warnings."""
    _cached_or_404(book_id)
    _require_idle(book_id)
    try:
        book = await pipeline.regenerate_trailer(book_id)
    except LLMError as err:
        raise ApiError(502, "llm_error", f"The model call failed: {str(err)[:200]}") from err
    except pipeline.PipelineError as err:
        raise ApiError(422, "invalid_book", str(err)) from err
    return {"book_id": book_id, "trailer": book.trailer.model_dump(), "warnings": book.warnings}
