# Book Context Analyzer

Upload a TXT or DRM-free EPUB book; get its contexts (segments and storylines),
the emotional level, characters and reader feeling of each context, and a
30-second trailer script. The full spec is in `CLAUDE.md`.

## Quick start (one command)

Requirements: Python 3.11+, Node 20+ and an Anthropic API key.

```bash
cp .env.example .env     # first time only; then set ANTHROPIC_API_KEY in .env
./start.sh
```

`start.sh` starts the backend (port 8000) and the frontend (port 5173) and
prints the URL to open: **http://localhost:5173**. On the first run it also
creates `.venv` and installs the Python and Node packages. Server output goes
to `logs/backend.log` and `logs/frontend.log`. Press Ctrl-C to stop both.

Metrics for every analysed book: `.venv/bin/python -m backend.cli stats`
writes `reports/metrics.md` (re-run it after new uploads).

The sections below describe running each part by hand.

## Running the backend

Requirements: Python 3.11+ and an Anthropic API key.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env          # then set ANTHROPIC_API_KEY in .env
.venv/bin/uvicorn backend.api:app --port 8000
```

The API is at http://localhost:8000 (interactive docs at `/docs`). CORS is open
for the Vite dev server at http://localhost:5173. Models, concurrency and
prompt versions are set in `config.yaml`.

### Endpoints

| Endpoint | Does |
| --- | --- |
| `POST /books` (multipart field `file`) | Upload; returns `{book_id, cached, stage}`. A cached book returns `cached: true` at once. |
| `GET /books/{id}/status` | `{stage, progress, message}`; stages `queued, ingesting, profiling, extracting, merging, storylines, trailer, done, error`. `progress` is overall, 0 to 1. |
| `GET /books/{id}` | The full `book.json`, including `warnings` and `trailer.warnings`. |
| `GET /books/{id}/text?from=P0004.S2&to=P0006.S2` | The sentences in range plus one paragraph of context each side; each sentence has `in_range`. |
| `PUT /books/{id}/profile` (JSON `{"profile": "memoir"}`) | Re-run the analysis with that profile; poll `status`. |
| `POST /books/{id}/trailer` | Regenerate only the trailer; returns it with the updated warnings. |
| `GET /books` | Cached books, for the demo picker. |

Errors are JSON: `{"error": {"code": "...", "message": "..."}}`. Codes include
`unsupported_file_type` (415), `drm_protected`, `empty_book`,
`unreadable_file`, `invalid_request` (422), `bad_range` (400),
`book_not_found`, `job_not_found` (404), `book_not_ready`, `job_running` (409)
and `llm_error` (502).

### Example

```bash
curl -s -F "file=@books/a_scandal_in_bohemia.txt" localhost:8000/books
# {"book_id":"76e0…","cached":false,"stage":"queued"}
curl -s localhost:8000/books/76e0…/status
# {"book_id":"76e0…","stage":"extracting","progress":0.317,"message":"extracting 1/3"}
curl -s localhost:8000/books/76e0… > book.json
curl -s "localhost:8000/books/76e0…/text?from=P0004.S2&to=P0006.S2"
```

### Notes

- Results are cached in `backend/cache/{sha256}_{prompts_hash}.json`; changing a
  prompt version in `config.yaml` invalidates the cache.
- Jobs live in memory: a server restart forgets running jobs (finished books
  stay cached). Uploads are kept in `backend/uploads/`.
- Every model call is logged to `logs/calls.jsonl` (tokens, cost, seconds; never
  book text).

### Command line and tests

```bash
.venv/bin/python -m backend.cli run books/a_scandal_in_bohemia.txt   # full pipeline, prints a summary
.venv/bin/python -m backend.cli revalidate                           # re-check cached books, no model calls
.venv/bin/python -m backend.cli stats                                # reports/metrics.md for all cached books
.venv/bin/python -m pytest                                           # all model calls are mocked
```

## Running the frontend

Requirements: Node 20+ and the backend running on port 8000.

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173
npm run build      # type-check and production build
```

The API base URL comes from `VITE_API_URL` (default `http://localhost:8000`);
copy `frontend/.env.example` to `frontend/.env.local` to change it. The page
keeps the open book in the URL (`#book=<id>`), so a reload returns to it.
