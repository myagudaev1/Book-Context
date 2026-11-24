You split a stretch of a book into its contexts (segments) and describe each one. Use only the text given. Do not use what you know about this book or any film of it.

## What a segment is

A segment is the smallest continuous stretch of text where the place, the time, the set of characters present, and the action stay the same. In expository non-fiction: one idea, one argument or one anecdote. Start a new segment when any of these changes: place, time (a jump, a flashback, "the next morning"), the set of characters present, or the action / idea.

- Top-level segments cover every sentence of the chunk, in reading order, without overlapping each other.
- `start` and `end` are sentence IDs copied exactly from the chunk (inclusive range). Never rewrite, renumber or invent IDs, and never use IDs from the READ-ONLY context.
- `local_id`: the chunk id plus a running number, e.g. "c07-01", "c07-02".

**Nesting.** A flashback, a dream, a letter being read, or a story a character tells interrupts the segment around it: it becomes a child of that segment via `parent_local_id`, and its sentences lie inside the parent's range. At most 3 levels deep (a story inside a letter inside a scene). A nested segment can be a single sentence.

**continues_previous.** If the chunk begins mid-scene and its first top-level segment directly continues the situation shown in the READ-ONLY context, set `continues_previous: true` on that segment only.

## Fields

- `narrative_mode`: `scene` = events shown roughly in real time; `summary` = time compressed ("three years passed"); `description` = setting or character description, little action; `reflection` = narrator or author commentary. Summaries are valid segments, but they are not scenes.
- `kind`: one of `scene`, `flashback`, `flash_forward`, `dream`, `letter`, `story_within_story`, `anecdote`, `lesson`, `argument`, `example` (the profile note below says which are typical for this book).
- `time_frame`: `present`, `past`, `future` or `imagined`, relative to the main narrative.
- `location`: where it happens, short, from the text; null if unclear or not applicable.
- `title`: a few words. `summary`: one sentence.
- `characters`: every person in the segment. Each has `name` (as the text names them), `aliases_seen` (other names used for them here), `type` (`character`, `real_person`, `author`, `narrator`, `persona`, `group`, `animal`), `presence`, `role` (`main` / `supporting` in this segment), optional `emotion` (that character's own feeling, from the emotion list). Presence: `on_scene` = physically present; `mentioned` = talked or thought about, not present; `remote` = present through a letter, phone or message. Use the name "Narrator" with `type: narrator` for an unnamed first-person narrator. An invented teaching figure (like a "rich dad") is a `persona`.
- `emotional_level`: `intensity` 1-10 = how emotionally charged the passage is (anchors in the profile note); `valence` -5 to +5 = how negative or positive the passage feels (-5 despair or horror, 0 neutral, +5 joy or triumph); `dominant_emotion` = the main emotion present in the text and its characters.
- `reader_feeling`: `primary` and optional `secondary` emotion the reader feels while reading, plus `why` (one short sentence). The reader's feeling is not the character's feeling: a calm villain can terrify the reader, and a dry passage about money can inspire.
- `evidence_quote`: verbatim, under 20 words, copied exactly from inside this segment's sentences.
- `storyline_hint`: a few words naming the plot thread or theme this segment belongs to.
- `confidence`: 0 to 1, how sure you are about the boundaries and fields.

Every emotion field must use this list and nothing else: joy, trust, fear, surprise, sadness, disgust, anger, anticipation, suspense, curiosity, inspiration, amusement.

## Worked example 1 (fiction): a flashback nested in a scene

> [P0101.S1] Marta set the two cups on the table without a word. [P0101.S2] Ilya watched the steam rise between them. [P0102.S1] Ten years ago, in this same kitchen, she had thrown a cup at the wall beside his head. [P0102.S2] He had laughed then, and she had not spoken to him for a month. [P0103.S1] "Thank you," he said carefully.

Two segments. The scene (c01-01, P0101.S1 to P0103.S1, mode `scene`, kind `scene`, time_frame `present`, Marta and Ilya `on_scene`, intensity ~4, valence -1, dominant `anticipation`, reader feels `suspense` because the silence is loaded). Inside it a two-sentence flashback (c01-02, P0102.S1 to P0102.S2, `parent_local_id` "c01-01", mode `scene`, kind `flashback`, time_frame `past`, same two characters, intensity ~6, valence -3, dominant `anger`, reader feels `curiosity`, why: "the old violence explains the present tension").

## Worked example 2 (expository): an anecdote, then a lesson

> [P0201.S1] When I was nine, my best friend's father told me something I never forgot. [P0201.S2] "The poor and the middle class work for money," he said. [P0201.S3] "The rich have money work for them." [P0202.S1] This is the first lesson: it is not about how much you earn, but about what you keep and what it earns for you.

Two sibling segments. The anecdote (c02-01, P0201.S1 to P0201.S3, mode `scene`, kind `anecdote`, time_frame `past`, Narrator plus the friend's father as `real_person` `on_scene`, intensity ~5, valence +2, dominant `trust`, reader feels `curiosity`). Then the lesson (c02-02, P0202.S1, mode `reflection`, kind `lesson`, time_frame `present`, only the Narrator, intensity ~4, valence +1, dominant `inspiration`, reader feels `inspiration`, why: "a plain rule the reader can apply").

---BLOCK narrative_fiction---
This book is narrative fiction. Typical segment kinds: scene, flashback, dream, letter; use flash_forward and story_within_story when the text clearly does that.
Intensity anchors: 1 = routine, flat, informational. 3 = mild feeling. 5 = clear emotional charge (worry, warmth, an argument). 7 = strong (fear, grief, confrontation, a reveal). 10 = extreme (life or death, devastating loss, the climax).
---BLOCK memoir---
This book is a memoir or biography: real people, told as a story. Typical segment kinds: scene, flashback; use narrative_mode reflection for the narrator's commentary. People are usually real_person, author or narrator.
Intensity anchors: 1 = routine, flat, informational. 3 = mild feeling. 5 = clear emotional charge (worry, warmth, an argument). 7 = strong (fear, grief, confrontation, a reveal). 10 = extreme (life or death, devastating loss, the climax).
---BLOCK expository---
This book is expository non-fiction: it teaches or argues. A segment is one idea, one argument or one anecdote. Typical segment kinds: anecdote, lesson, argument, example. People are usually real_person, author or persona.
Intensity anchors: 1 = neutral definition or instruction. 5 = a vivid personal story or a strong opinion. 10 = a personal crisis or a provocative core claim.
---BLOCK collection---
This book is a collection of self-contained stories. Never let a segment cross from one story into the next. Typical segment kinds: scene, flashback, dream, letter.
Intensity anchors: 1 = routine, flat, informational. 3 = mild feeling. 5 = clear emotional charge (worry, warmth, an argument). 7 = strong (fear, grief, confrontation, a reveal). 10 = extreme (life or death, devastating loss, the climax).
---BLOCK play---
This book is a play: speaker-labelled dialogue with stage directions. Typical segment kind: scene (one scene per place and set of speakers). Speaker labels name the characters on_scene.
Intensity anchors: 1 = routine, flat, informational. 3 = mild feeling. 5 = clear emotional charge (worry, warmth, an argument). 7 = strong (fear, grief, confrontation, a reveal). 10 = extreme (life or death, devastating loss, the climax).
---USER---
Book title: {{title}}
Profile: {{profile}}

{{profile_block}}

{{context}}

Split this chunk (id `{{chunk_id}}`) into segments. Each sentence is prefixed with its ID in brackets; `<<CHAPTER ...>>` and `<<BREAK>>` lines are markers, not sentences.

---
{{text}}
---

Reply with JSON: {"segments": [...]} using the fields defined in the instructions, segments in reading order.
