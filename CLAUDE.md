# Book Context Analyzer (Videfy take-home task)

Read this file before every task. It is the single source of truth for the project. If a request conflicts with this file, ask before acting.

## 1. Goal

A local web app. The user uploads any book (TXT or DRM-free EPUB): a novel like Harry Potter, a self-help book like Rich Dad Poor Dad, a memoir, a story collection, a play. The app:

1. Splits the book into **all of its contexts** and shows them in a visual representation.
2. For **each context**, shows:
   - its **emotional level**
   - the **characters** in it
   - what the **reader feels** while reading it
3. Uses all contexts to write a **script for a 30-second trailer** of the book.

Deadline: live demo on Thursday 26 Nov 2026 at 8:15. A reliable, clear, good-looking core beats extra features. Do not build anything outside this file without asking.

### Out of scope

PDF input, DRM-protected books, image-based books (comics, picture books), video rendering, user accounts, deployment, databases, character appearance bibles, multi-language UI.

## 2. Definitions (the heart of the task)

### 2.1 Context = two levels

**Segment** (the unit the user clicks on)
- The smallest continuous stretch of text where the **place, the time, the set of characters present, and the action** stay the same. In expository non-fiction: one idea, one argument or one anecdote.
- A new segment starts when any of these changes: place, time (a jump, a flashback, "the next morning"), the set of characters present, or the action / idea.
- Addressed by **sentence IDs** (`start`, `end`), never by paragraph or chapter. A segment can be one sentence long (a two-line flashback) or cross a chapter break. Chapters are metadata only.
- Segments can be **nested**: a flashback inside a scene, a story told by a character, a letter being read. `parent_id` points to the containing segment. Maximum depth 3 (needed for frame narratives like *Frankenstein*).
- `narrative_mode`: `scene` (events shown roughly in real time), `summary` ("three years passed"), `description` (setting or character description, little action), `reflection` (narrator commentary). Summaries are valid segments, but they are not scenes.
- `kind` (depends on the book profile): `scene`, `flashback`, `flash_forward`, `dream`, `letter`, `story_within_story`, `anecdote`, `lesson`, `argument`, `example`.
- `time_frame`: `present`, `past`, `future`, `imagined`, relative to the main narrative.

**Storyline** (a thread through the book)
- A group of segments that belong to the same thread. **Not continuous**: it can appear in chapters 2, 9 and 17.
- Fiction, memoir, play: plots and subplots. Expository: themes. Collection: one storyline group per story.
- 3 to 12 storylines per book. Every segment has one primary storyline and at most one secondary. Every storyline has at least 2 segments.

### 2.2 Emotional level (per segment)

| Field | Scale | Meaning |
| --- | --- | --- |
| `intensity` | 1 to 10 | How emotionally charged the passage is |
| `valence` | -5 to +5 | Negative to positive feeling of the passage |
| `dominant_emotion` | one value from the emotion list | The main emotion present in the text and its characters |

Intensity anchors (put these in the prompt):
- Fiction / memoir: 1 = routine, flat, informational. 3 = mild feeling. 5 = clear emotional charge (worry, warmth, an argument). 7 = strong (fear, grief, confrontation, a reveal). 10 = extreme (life or death, devastating loss, the climax).
- Expository: 1 = neutral definition or instruction. 5 = a vivid personal story or a strong opinion. 10 = a personal crisis or a provocative core claim.

### 2.3 Characters (per segment)

Each entry: `name`, `aliases_seen`, `type` (`character`, `real_person`, `author`, `narrator`, `persona`, `group`, `animal`), `presence`, `role` (`main`, `supporting`), and optional `emotion` (that character's own feeling, from the emotion list).

`presence` matters: only `on_scene` characters are physically there.
- `on_scene`: physically present in the segment
- `mentioned`: talked or thought about, not present
- `remote`: present through a letter, phone, message
- Use `Narrator` for an unnamed first-person narrator. "Rich Dad" and "Poor Dad" are `persona`.

### 2.4 Reader feeling (per segment)

`reader_feeling`: `primary` and optional `secondary` from the emotion list, plus `why` (one short sentence).

The reader's feeling is **not** the character's feeling: a calm villain can terrify the reader, and a dry chapter about money can inspire.

### 2.5 Emotion list (fixed, used everywhere)

`joy, trust, fear, surprise, sadness, disgust, anger, anticipation, suspense, curiosity, inspiration, amusement`

One fixed color per emotion, shared across the whole UI.

### 2.6 Book profiles

Detected once per book, user can override in the UI. The profile changes prompt wording and UI labels only, not the data model.

| Profile | Example | Typical segment kinds | UI label for people | UI label for storylines |
| --- | --- | --- | --- | --- |
| `narrative_fiction` | Harry Potter | scene, flashback, dream, letter | Characters | Storylines |
| `memoir` | a biography | scene, flashback, reflection | People | Life threads |
| `expository` | Rich Dad Poor Dad | anecdote, lesson, argument, example | People | Themes |
| `collection` | short stories | as fiction, per story | Characters | Stories |
| `play` | Hamlet | scene | Characters | Storylines |

## 3. Pipeline

```
upload -> ingest -> profile -> number sentences -> chunk -> extract (parallel)
       -> validate and join -> merge characters -> storylines -> trailer -> book.json (cached)
```

1. **Ingest**: EPUB via `ebooklib` + BeautifulSoup following the spine; TXT via `charset-normalizer`. DRM check (`META-INF/encryption.xml` or parse failure) returns a clear error. Strip Project Gutenberg headers and footers. Chapter detection fallback chain: EPUB spine/TOC, then heading regexes (Chapter 12, CHAPTER XII, Part Two, Lesson 3, a roman numeral or number alone on a line, "Глава 3"), then scene-break markers (`***`, `* * *`, `#`), then no chapters. Drop front and back matter by title rules, then a cheap LLM yes/no check on the first and last 3 sections.
2. **Profile**: one cheap LLM call on 3 samples (start, middle, end, about 3k tokens total) returning `{profile, genre, pov, language, confidence}`.
3. **Number sentences**: paragraphs then sentences (`pysbd`). IDs like `P0412.S3`. Chapter starts become inline markers `<<CHAPTER 7: title>>`.
4. **Chunk**: about 8k tokens, cut only between paragraphs. Each chunk carries read-only context: the last 2 to 3 paragraphs of the previous chunk and the summary of the last open segment.
5. **Extract**: one cheap-model call per chunk, in parallel (asyncio semaphore, 6). Returns segments as JSON (schema in section 5). Prompts forbid using outside knowledge of the book: "Use only the text given. Do not use what you know about this book or any film of it."
6. **Validate and join**: pydantic validation, one retry with the error message, then mark the chunk failed and continue. Code checks: IDs exist, start <= end, children inside parents, siblings do not overlap, scores in range, evidence quote found in the range (fuzzy match; if not found, lower `confidence`). Join segments with `continues_previous: true` to the previous chunk's last open segment if characters and location mostly match.
7. **Merge characters**: one strong-model call with all names, aliases, types and segment IDs (not the book text). Returns a global list `{id, name, aliases, type, description}` and a local-to-global map.
8. **Storylines**: one strong-model call with each segment's ID, position, kind, summary, characters and `storyline_hint`. Returns storylines and assignments. Validate in code (every segment assigned, 3 to 12 storylines, none with fewer than 2 segments).
9. **Trailer**: segment selection in code, then one strong-model call (section 6).
10. **Save** `book.json` to `backend/cache/{sha256_of_file}_{prompts_hash}.json`, where `prompts_hash` is a short hash of all prompt versions (`backend.config.prompts_hash`), so changing any prompt version invalidates the cache.

### 3.1 Engine `gemini_hybrid` (branch `gemini-decision`)

`config.yaml` has a switch `engine: claude | gemini_hybrid` (default `gemini_hybrid` with `segmenter: decision` on branch `gemini-decision`; `main` and `demo-v1` keep `claude`). With `claude` the pipeline above runs unchanged and `prompts_hash` has the same value as at tag `demo-v1`, so older cache files still load. With `gemini_hybrid` the closed-set classification work moves to **Gemini Decision 1** (a decision model: one shared input, many yes/no, choice and score questions per call, calibrated probabilities, no generated tokens). Generative models stay only where words are needed. Scene boundary detection is the same in both engines.

```
upload -> ingest (Decision: front matter) -> profile (Decision) -> number sentences -> chunk
       -> extract (Haiku, slim output) -> validate and join -> label segments (Decision, one call per segment)
       -> reader "why" (Haiku, 25 segments per call) -> merge characters (code pairs + Decision + union-find)
       -> storylines (Haiku names, Decision assigns) -> trailer (Decision spoiler guard, Sonnet writes, Decision checks)
```

| Stage | `claude` | `gemini_hybrid` |
| --- | --- | --- |
| Front matter | up to 6 Haiku calls | 1 Decision call, one yes/no per section, threshold from config |
| Profile | 1 Haiku call | 1 Decision call: choice for `profile`, `pov`, `genre` (fixed list plus "other"); language detected in code; `confidence` = top probability |
| Extract | Haiku, `extract_v3`, all fields | Haiku, `extract_v4`: boundaries, nesting, `continues_previous`, title, summary, location, character names with aliases and type, narrator, narrative level, `storyline_hint` |
| Segment labels | part of extract | 1 Decision call per segment, on the segment's own sentences (each nested child is replaced by one placeholder line, so a parent's quote never comes from a child): intensity and valence (score), dominant emotion, reader feeling (second option above 0.25 becomes `secondary`), narrative mode, kind, time frame, per character presence / role / emotion, evidence sentence (a real sentence of the segment, so the quote is always found). Top probabilities are kept in `segment.decision` |
| Reader "why" | part of extract | Haiku, `reader_why_v1`, 25 segments per call |
| Character merge | 1 Sonnet call | code proposes pairs, 1 Decision call (yes/no per pair), union-find in code; never joins two characters who are `on_scene` in the same segment; Haiku describes the top 8 characters |
| Storylines | 1 Sonnet call | Haiku names 3 to 12 threads, 1 Decision call assigns each segment (choice plus "other"), code enforces the rules |
| Trailer | code selection, Sonnet | same, plus a Decision spoiler check on candidates (fiction) and a Decision check of the script |

Fallbacks: a Decision safety block (HTTP 400 with a safety code, raised as `DecisionBlocked`) or a failed Decision stage falls back to the Claude path of that stage (per segment: Haiku with `label_segment_v1`). Fallbacks are counted in `stats`.

### 3.2 Segmenter `decision` (Phase B, engine `gemini_hybrid` only)

`segmenter: haiku | decision` in `config.yaml` (`haiku` is the Phase A behaviour; `decision` is the default on branch `gemini-decision`). With `decision`, Gemini Decision finds the contexts and Haiku only writes their words:

1. **Pass 1**, windows of about 6,000 tokens that each own a block of sentences and show about 300 tokens on both sides: per sentence, "does a new context start here, and what changes" (`same`, `place`, `time`, `people`, `action`, `embed_start`, `embed_end`). Candidates above `thresholds.candidate` become draft cuts only at local peaks (the strongest within `peak_radius` sentences each side, at least `min_cut_gap` sentences apart; the start and end of a short embedded passage both stay). For each cut where a letter, flashback, dream or told story starts at `thresholds.passage_start` or more, one small call asks which of the next `sentence_end_options` sentences is the first one back in the story (or "later"); the answer is that sentence's probability in pass 2. Protected (forced) cuts: an `embed_start` or `embed_end` cut at `thresholds.protect` or more, and a sentence-level end answered at `thresholds.protect` or more.
2. **Pass 2**, dynamic programming in code (`backend/pipeline/dp_segmenter.py`, no model call): the cuts that maximise the sum of log p at cuts, log(1 - p) at every other sentence, a log-normal length score per context, -(ln words - ln `preferred_words`)^2 / (2 `sigma`^2), and minus `cut_price` per cut. Protected cuts are forced, a context that starts at a protected embedded start is not penalised for being short, and no context is over `max_context_words` (2,500). `cut_price`, `preferred_words` and `sigma` are set per profile group (`segmenter_settings.dp.fiction` and `.expository`). The split question ("does this draft hold more than one") is asked only as a fallback for a draft still over the cap. The full rule of what makes a new context heads the shared input of pass 1 and of the split check, and every question repeats it in one line.
3. **Pass 3**, groups of contexts: `continues`, `inside` or `returns`, the kind, and "is this a different narrator" at each context start. A letter, flashback, dream or told story by kind counts as `inside` even when `nest` says `continues` (unless the context before is the same kind of passage); a told story needs a second sign for this: a different narrator starts there, or pass 1 saw an embedded passage begin at its first sentence. For every passage: "where does it end", with the starts of the next 5 contexts and `later`. A passage over several contexts of at most `max_context_words` becomes one context. Then, for other likely returns, which earlier context the text returns to.

`backend/pipeline/context_builder.py` (pure functions) builds the tree: an embedded passage by the same narrator, or one short passage by another that the text returns from right after (a letter read in a scene), is a real child; a told story that runs on is a narrative frame one level deeper; a passage closes where its end question says; a return either resumes the interrupted context or closes frames back to their anchor. The maximum depth of 3 counts frames and is enforced in the builder (a deeper level becomes a sibling and a warning). Every probability is stored in `backend/cache/{sha}_{hash}_contexts.json`.

In the full pipeline (`backend/pipeline/describe.py`), Haiku then writes only the words of the fixed contexts (`describe_segments_v1`: title, summary, location, narrator, cast, storyline hint), several consecutive contexts per call (`describe_tokens`, about 2,000), all calls in parallel; a reply whose IDs differ from the listed ones fails validation and is retried once, then the contexts keep a placeholder title and a warning. Each batch goes to the label stage as soon as its words arrive. Narrative frames come from the segmenter's tree instead of `build_frames`, sibling merging is skipped, and `fold_frames` runs after the character merge as before. Status stages are unchanged; the timing keys are `segmenting` and `labelling`. The prompts hash changes only with `segmenter: decision`.

Fallbacks: a pass-1 window refused by the Decisions API (`DecisionBlocked`) is split by Haiku with the `extract_v4` path and its cuts are protected; a refused call of a later pass uses defaults (no split, no passage end, the nesting pass 1 suggested); both are counted in `stats.fallbacks`. If the segmenter fails, or gives fewer than 3 contexts or more than one context per 80 words on average, the whole book goes to the Haiku segmenter and the reason is in `stats.segmenter_fallback` and the warnings. Hand labels for evaluation: `label-sheet` and `label-import` (reports/labels/, git-ignored).

### 3.3 Words `lazy` (branch `lean`, engine `gemini_hybrid` with segmenter `decision` only)

`words: eager | lazy` in `config.yaml`, default `eager` (the 3.2 behaviour, unchanged, same prompts hash). With `lazy` the main run writes no words per context: writing happens only for storyline names, the trailer, and on demand when a user opens a context. Lazy prompts and overrides are listed under `lazy_prompt_versions` and are part of the prompts hash only with `lazy`. The CLI takes `--words eager|lazy`.

```
upload -> ingest -> profile -> number sentences -> [segmenter (Decision) | names (Haiku, per chunk)]
       -> candidates (code) -> label (Decision, one call per context) -> placeholders (code)
       -> merge characters -> storylines (Haiku names from evidence, Decision assigns by text) -> trailer
```

1. **Names** (`backend/pipeline/lazy.py`, `names_v1`): one Haiku call per chunk (`hybrid_chunk_tokens`, plain text without sentence IDs) returns only `{name, aliases_seen, type}` per person. It starts as soon as the sentences are numbered, at the same time as the segmenter. A failed chunk is a warning, never a failed run.
2. **No describe step.** A context's candidate characters are the names whose name or alias appears in its own text (whole-word match; capitalized names case-sensitive, descriptions like "the creature" in any case; nested contexts' sentences excluded), at most 20, most often named first. A narrator found in an overlapping chunk is a candidate whenever the context says "I", "me" or "my". Decision decides presence, role and emotion as in 3.1, and with `decision_segment_v5` also "who tells this passage" among the narrator candidates (plus `other`); the answer is the segment's `narrator`, which frames need. Character descriptions (`describe_characters`) are not written.
3. **Placeholders** after labelling: `title` = the first 8 words of the evidence sentence (ellipsis if cut), `summary` = "", `reader_feeling.why` = a plain default, `location` = null, `storyline_hint` = "", and `words_pending: true`. Frames keep their code titles ("Victor's tale"). The character merge reads evidence sentences instead of summaries.
4. **Storylines**: Haiku names 3 to 12 threads (`storylines_names_v2`) from one line per context with its evidence sentence and on-scene people (no summaries). Decision assigns each context in its own call (`decision_storyline_v3`) whose input is the threads plus that context's own text; a failed call takes its neighbour's answer. Rules as in 3.1.
5. **Trailer**: selection stays in code. Sonnet (`trailer_v3`) gets only the selected contexts' text, at most 300 words each and cut at a sentence end, plus their labels and quotes; no other context text. The spoiler guard and the script check (`decision_trailer_v3`) read the same texts instead of titles and summaries.
6. **On demand** (`backend/pipeline/words.py`, `segment_words_v1`): `GET /books/{id}/segments/{segment_id}/words` makes one Haiku call with the context's own text (up to 2,500 words) and labels, writes `title`, one-sentence `summary` and reader `why`, saves them into the cached book.json (`words_pending: false`) and returns them; the next request reads the cache. On-demand calls and cost are counted in `stats.words_on_demand_calls` and `words_on_demand_cost_usd`, not in the run's cost. The API serves the books of the `words` mode in `config.yaml`, as with `engine` and `segmenter`.

Rules for Decision questions: questions cannot see each other and the model never sees the question keys, so every question text is self-contained (it names the segment or character). A choice always spreads probability over its options, so every choice either has a catch-all option (`other`) or is marked exhaustive in the prompt file.

## 4. Models and config

All LLM calls go through **LiteLLM** so providers are swappable. Models are set in `config.yaml`, never hardcoded:

```yaml
models:
  cheap: anthropic/claude-haiku-5-5     # front-matter check, profile, extraction
  strong: anthropic/claude-sonnet-5-5   # character merge, storylines, trailer
temperature:
  default: 1   # the Claude 5.5 models accept only temperature 1
  trailer: 1
concurrency: 6
chunk_tokens: 8000
prompt_versions:            # one version per prompt; render_prompt loads {name}_{version}.md
  front_matter: v1
  profile: v1
  extract: v1
  merge: v1
  storylines: v1
  trailer: v1
```

Because the Claude 5.5 models only accept temperature 1, pipeline results are not fully deterministic across runs.

Engine switch and Decision settings (same file):

```yaml
engine: claude                # claude | gemini_hybrid (section 3.1)
decision:
  model: gemini-decision-1
  usd_per_million_input_tokens: 0.10   # output is free
  concurrency: 16             # its own semaphore
  rpm: 1000                   # simple requests-per-minute limiter
  max_tokens_per_call: 240000 # API limit 262,144 including all questions
  thresholds: {front_matter: 0.5, secondary: 0.25, near_tie: 0.05, same_character: 0.5, spoiler: 0.5}
hybrid_concurrency: 32        # parallel Claude calls with gemini_hybrid; `concurrency` stays for engine claude
hybrid_chunk_tokens: 4000     # chunk size with gemini_hybrid; `chunk_tokens` stays for engine claude
hybrid_prompt_versions:       # extra prompts and overrides, used and hashed only with gemini_hybrid
  extract: v4
  decision_segment: v1
  # ...
```

- Decision calls are the one exception to "everything through LiteLLM": they go through `llm.decide()` (SDK `google-genai`, `client.aio.decisions.create`, API version `v1beta`), because LiteLLM has no Decisions endpoint. `decide()` validates limits (1 to 1,000 questions, 2 to 255 options or levels), splits oversized requests and merges the answers, retries 429 and 5xx with backoff, and raises `DecisionBlocked` on a safety block.
- `GEMINI_API_KEY` must belong to a paid-tier project: free-tier data is used by Google to improve its products, and the books are copyrighted.
- Decision calls are logged to `logs/calls.jsonl` like every other call, with `provider`, `questions` (count) and 0 output tokens, and are included in `track_usage()`.
- Decision question wording lives in `backend/prompts/decision_*_v*.md`: one `---BLOCK key---` per question, body in YAML (`kind`, `text`, `options` or `levels`, `catch_all` or `exhaustive`).

- API keys only in `.env` (`ANTHROPIC_API_KEY`, optionally `GEMINI_API_KEY`, `OPENAI_API_KEY`). Never sent to the frontend, never logged.
- Use JSON / structured output where the provider supports it. Always validate with pydantic.
- Log every call to `logs/calls.jsonl`: stage, model, input tokens, output tokens, cost in USD, seconds. Never log book text.
- Prompts live in `backend/prompts/*.md` with the version in the file name. No large prompts inline in Python.

## 5. Data model

### Segment (as returned by extraction, before merge)

```json
{
  "local_id": "c07-03",
  "start": "P0412.S3",
  "end": "P0412.S5",
  "parent_local_id": "c07-02",
  "continues_previous": false,
  "narrative_mode": "scene",
  "kind": "flashback",
  "time_frame": "past",
  "location": "the cupboard under the stairs",
  "title": "Short title",
  "summary": "One sentence.",
  "characters": [
    {"name": "Harry", "aliases_seen": ["the boy"], "type": "character", "presence": "on_scene", "role": "main", "emotion": "sadness"}
  ],
  "emotional_level": {"intensity": 6, "valence": -3, "dominant_emotion": "sadness"},
  "reader_feeling": {"primary": "sadness", "secondary": "anger", "why": "One short sentence."},
  "evidence_quote": "Verbatim, under 20 words",
  "storyline_hint": "Harry's life with the Dursleys",
  "confidence": 0.8
}
```

### book.json (final)

```
{
  meta: {title, author, language, word_count, chapters: [{index, title, first_sentence_id}]},
  profile: {profile, genre, pov, confidence, overridden: bool},
  characters: [{id, name, aliases, type, description, segment_count}],
  segments: [{id, ...segment fields with global character ids, parent_id, position_start, position_end (0 to 1 by word offset), storyline_id, secondary_storyline_id}],
  storylines: [{id, name, description, segment_ids}],
  arc: [{segment_id, position, intensity, valence}],
  trailer: {...section 6},
  stats: {segments, nested_segments, failed_chunks, quote_match_rate, tokens_in, tokens_out, cost_usd, seconds_by_stage},
  versions: {prompt_versions, models}
}
```

Also keep `sentences.json` (ID to text and chapter) next to it for highlighting.

With engine `gemini_hybrid`:
- Extraction (`extract_v4`) returns only the generative fields of the segment above; the labels (`narrative_mode`, `kind`, `time_frame`, `emotional_level`, `reader_feeling`, character `presence` / `role` / `emotion`, `evidence_quote`) are filled in by the label stage. The final `book.json` has the same segment shape for both engines.
- Each segment may carry an optional `decision` object with the top probabilities of its labels (for evaluation; the frontend ignores it). Segment `confidence` is set from them.
- `stats` also has `decision_calls`, `fallbacks` and `storyline_stretches` (separate stretches per storyline). `versions` also has `engine`.
- `stats.timeline`: stage -> `[start, end]` in seconds from the start of the run, background work (names, "why") included.

With words `lazy` (section 3.3), each segment has `words_pending: true` until its words are written on demand: `title` is then an evidence snippet (at most 8 words) and `summary`, `reader_feeling.why`, `location` and `storyline_hint` are placeholders. Character `description` is empty. `stats` adds `words_on_demand_calls` and `words_on_demand_cost_usd`. The rest of book.json has the same shape as with `eager`.

### Decision question and result (`backend/schemas.py`)

```
DecisionQuestion {key, kind: yes_no | choice | score, text, options: {id: description}, levels: [description], catch_all, exhaustive}
DecisionResult   {answers: {key: {kind, probabilities, top, top_probability, score}}, input_tokens, cost_usd, calls}
```

## 6. Trailer

Selection in code, not by the model:
- Fiction, memoir, play, collection: ignore the last 15% of the book (no spoilers). Pick 1 calm establishing segment, 2 to 3 rising segments, and the 1 to 2 highest-intensity segments, mostly from the largest storyline plus one other. Prefer `narrative_mode: scene`. Make sure the 2 to 3 most frequent characters appear.
- Expository: the most intense anecdote as the hook, the central conflict or idea, 2 to 3 key lessons.

Generation (strong model): input is meta, profile, main characters, storylines and the selected segments (summary, scores, quote), not the full text.
- Fiction structure: 0 to 5s hook, 5 to 20s build, 20 to 27s fast montage at the peak, 27 to 30s title card.
- Expository structure: 0 to 5s provocative question, 5 to 15s the story, 15 to 25s key ideas, 25 to 30s promise and title card.
- Describe visuals from the book's text only, never from a film adaptation.

Output: `{logline, shots: [{timecode_start, timecode_end, visual, voiceover, music_sfx, on_screen_text, source_segment_id, video_prompt}]}`.

Checks in code: 6 to 10 shots, 70 to 80 words of voiceover in total, shots cover 0 to 30s with no gaps. If a check fails, regenerate once.

## 7. API (FastAPI)

| Endpoint | Does |
| --- | --- |
| `POST /books` | Upload; returns `book_id` (sha256). Cached books return immediately. |
| `GET /books/{id}/status` | `{stage, progress, message}`; stages: ingesting, profiling, extracting n/N, merging, storylines, trailer, done, error |
| `GET /books/{id}` | Full `book.json` |
| `GET /books/{id}/text?from=&to=` | Sentences for a range plus one paragraph of context each side |
| `PUT /books/{id}/profile` | Override the profile and re-run from extraction |
| `POST /books/{id}/trailer` | Regenerate the trailer only |
| `GET /books/{id}/segments/{segment_id}/words` | `{segment_id, title, summary, why, pending, cached, seconds, cost_usd}`. Words `lazy`: the first request writes them (one Haiku call) and saves them into the cache; otherwise they come from the cache |
| `GET /books` | List cached books (for the demo picker) |

Background tasks with an in-memory job table. CORS for the Vite dev server.

## 8. Frontend (React + Vite + TypeScript + Tailwind + Recharts)

One page:
1. **Header**: upload drop zone, cached-book picker, progress bar by stage, then a badge with the detected profile (click to change).
2. **Storyline swimlanes (hero view)**: x = position in the book (0 to 100%), one lane per storyline, each segment a block colored by `reader_feeling.primary`, opacity by `intensity`. Nested segments (flashbacks, letters) drawn as a thinner hatched block inside or above their parent. Chapter ticks on top. Hover: title + scores. Click: opens the context panel.
3. **Emotional arc** under the lanes, same x axis: line of `valence`, dots sized by `intensity`, colored by reader feeling; filter by storyline; shared hover with the lanes.
4. **Context panel** (right side): title, kind, narrative mode, time frame, location; emotional level (intensity bar, valence, dominant emotion); characters with presence badges and their own emotion; reader feeling with the "why"; evidence quote; the original text with the segment's sentences highlighted; links to parent and nested segments; previous / next.
5. **Trailer view** (bottom): logline and shot cards with timecodes, voiceover, visual, music, video prompt; click a shot to open its source segment.
6. Legend: the 12 emotion colors.

With words `lazy`, the context panel calls `GET /books/{id}/segments/{segment_id}/words` when a context with `words_pending` is opened, shows the evidence snippet as the title and a small loading state for the summary and the "why" until they arrive, and keeps the answer for the session. Other views keep the snippet titles.

Labels follow the profile table in 2.6. Empty and error states: DRM error, unsupported file, failed chunks shown as gaps.

## 9. Repo layout

```
backend/
  ingest/        epub.py, txt.py, chapters.py, cleanup.py
  pipeline/      profile.py, sentences.py, chunk.py, extract.py, validate.py, merge.py, storylines.py, trailer.py, run.py,
                 decisions.py (builds Decision questions from prompt files), label.py (per-segment labels, gemini_hybrid),
                 segmenter.py + dp_segmenter.py + context_builder.py + describe.py (segmenter decision)
  prompts/       front_matter_v1.md, profile_v1.md, extract_v1.md, merge_v1.md, storylines_v1.md, trailer_v1.md,
                 gemini_hybrid only: extract_v4.md, reader_why_v1.md, label_segment_v1.md, describe_characters_v1.md,
                 storylines_names_v1.md, decision_front_matter_v1.md, decision_profile_v1.md, decision_segment_v1.md,
                 decision_merge_v1.md, decision_storyline_v1.md, decision_trailer_v1.md,
                 segmenter decision only: decision_contexts_v4.md, describe_segments_v1.md
  scripts/       decision_smoke.py (one live Decisions API call on an invented paragraph)
  schemas.py     pydantic models
  llm.py         call(): LiteLLM wrapper (retries, JSON validation, cost logging); decide(): Gemini Decisions API adapter
  api.py         FastAPI app
  cli.py         command line entry points (`--engine` overrides config; `compare` writes reports/engine_comparison.md)
  compare.py     engine comparison and run-to-run agreement, from cached results only
  labels.py      hand-labelled context boundaries and boundary metrics (P/R/F1, Pk, WindowDiff)
  cache/
  tests/
frontend/
  src/components/  Upload, ProfileBadge, Swimlanes, ArcChart, ContextPanel, Trailer, Legend
books/           test books (added by the user)
logs/
config.yaml
.env.example
```

## 10. Engineering rules

- Python 3.11+, type hints, pydantic for every data structure crossing a boundary.
- Small modules, one responsibility each. No speculative abstractions.
- Every phase ends with tests passing and a short written report: what was built, how it was verified, open issues.
- Use the cheapest sufficient test input: run LLM stages on a short story first, never on a full novel while debugging.
- Never log or print full book text. Quotes in output stay under 20 words.
- Do not add features outside this file. If something is unclear, stop and ask.
