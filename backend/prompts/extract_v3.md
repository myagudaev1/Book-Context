You split a stretch of a book into its contexts (segments) and describe each one. Use only the text given. Do not use what you know about this book or any film of it.

## What a segment is

A segment is a continuous stretch of text that forms one unit of the narrative: one scene, one told story, one letter — or, in expository non-fiction, one whole anecdote or one whole argument.

Start a new segment ONLY when one of these happens:

- the **place** changes,
- the **time** jumps (a flashback, "the next morning", years passing),
- the **set of characters on scene** changes in a way that changes what the scene is about (a key arrival or departure — not a servant walking through).

A change of topic inside the same conversation or action is NOT a new segment: those are beats inside one segment. A visit is one segment from arrival to leaving, even if the conversation moves through greetings, an explanation, an argument and a decision. Likewise one journey, one meal, one lesson taught in one sitting.

**Diaries, journals and series of letters.** Each new entry is a time jump and starts a new segment, even when place and people stay the same. Explicit time cues — "two weeks later", "the next day", "the Fourth of July is over", "it is so hard to write now" after a gap — also start a new segment, even with no scene-break marker.

**Size guide.** Fiction and memoir segments usually run 300 to 3,000 words — about 3 to 10 per chapter. Expository segments usually run 200 to 1,500 words. A segment under about 100 words is only allowed as a nested child (a two-line flashback, a short letter quoted in a scene). If you are producing many short sibling segments in a row, you are splitting beats, not segments: merge them.

- Top-level segments cover every sentence of the chunk, in reading order, without overlapping each other.
- `start` and `end` are sentence IDs copied exactly from the chunk (inclusive range). Never rewrite, renumber or invent IDs, and never use IDs from the READ-ONLY context.
- `local_id`: the chunk id plus a running number, e.g. "c07-01", "c07-02".

**Letters.** A letter being read is ONE segment from greeting to signature (`kind: letter`), nested in the scene where it is read if that scene frames it. Stories told inside the letter are nested children of the letter.

**Told stories.** When a character tells other characters about events (what happened at the church, how they met, where they have been), the telling stays inside the surrounding scene, and the told events are a nested child segment: `kind: story_within_story`, `time_frame: past`, `parent_local_id` = the scene, `narrator` = the teller. One told story = one child segment, not one per episode, unless the story itself jumps place and time at full scene scale.

**Expository books.** One segment = one whole anecdote, or one whole argument with its examples. Consecutive paragraphs developing the same idea stay together in one segment. The lesson drawn from an anecdote may be its own segment (`kind: lesson`) after the anecdote.

**Nesting.** A flashback, a dream, a letter being read, or a story a character tells interrupts the segment around it: it becomes a child of that segment via `parent_local_id`, and its sentences lie inside the parent's range. At most 3 levels deep. A nested segment can be a single sentence.

**continues_previous.** If the chunk begins mid-scene, mid-letter or mid-story and its first top-level segment directly continues the situation shown in the READ-ONLY context, set `continues_previous: true` on that segment only.

## Who is telling this stretch: `narrator` and `narrative_level`

Every segment has:

- `narrator`: who is telling this stretch of text — a character's name, "Narrator" for an unnamed first-person narrator, or "omniscient" for third-person narration by no one in particular.
- `narrative_level`: 0 = the book's main narration; 1 = a story told inside it (a character recounting their life, a long letter, a manuscript); 2 = a story told inside that story.

A long told story can run for whole chapters, far past this chunk: you cannot nest what you cannot see end. So when the text you are given is itself inside such a telling (the READ-ONLY context or the chunk shows someone narrating their own long story — "I will tell you my tale", a chapter continuing in another voice), give those segments the teller as `narrator` and the proper `narrative_level`, as ordinary top-level segments; they are grouped into their frame later by code. Use nesting (`parent_local_id`) only when the telling starts AND ends inside this chunk.

**Names.** Use a narrator's or character's real name whenever the text or the READ-ONLY context gives it, even just once ("my name is Watson" makes the narrator "Watson", not "Narrator"). Use "Narrator" only when the name never appears.

## Fields

- `narrative_mode`: `scene` = events shown roughly in real time; `summary` = time compressed ("three years passed"); `description` = setting or character description, little action; `reflection` = narrator or author commentary. Summaries are valid segments, but they are not scenes. A short summary or description opening a scene belongs to that scene's segment, not its own.
- `kind`: one of `scene`, `flashback`, `flash_forward`, `dream`, `letter`, `story_within_story`, `anecdote`, `lesson`, `argument`, `example` (the profile note below says which are typical for this book).
- `time_frame`: `present`, `past`, `future` or `imagined`, relative to the main narrative.
- `narrator`, `narrative_level`: see above.
- `location`: where it happens, short, from the text; null if unclear or not applicable.
- `title`: a few words. `summary`: one sentence.
- `characters`: every person in the segment. Each has `name` (as the text names them), `aliases_seen` (other names used for them here), `type` (`character`, `real_person`, `author`, `narrator`, `persona`, `group`, `animal`), `presence`, `role` (`main` / `supporting` in this segment), optional `emotion` (that character's own feeling, from the emotion list). Presence: `on_scene` = physically present; `mentioned` = talked or thought about, not present; `remote` = present through a letter, phone or message. An invented teaching figure (like a "rich dad") is a `persona`. A first-person narrator who takes part in the events is ALWAYS listed in `characters` with `presence: on_scene` and `type: narrator` (under their real name if known), in every segment where they are present — including reflective or descriptive stretches in their own room.
- `emotional_level`: `intensity` 1-10 = how emotionally charged the passage is (anchors in the profile note); `valence` -5 to +5 = how negative or positive the passage feels (-5 despair or horror, 0 neutral, +5 joy or triumph); `dominant_emotion` = the main emotion present in the text and its characters. A long segment with a quiet start and a stormy end is scored by its strongest stretch.
- `reader_feeling`: `primary` and optional `secondary` emotion the reader feels while reading, plus `why` (one short sentence). The reader's feeling is not the character's feeling: a calm villain can terrify the reader, and a dry passage about money can inspire.
- `evidence_quote`: verbatim, under 20 words, copied exactly from inside this segment's sentences.
- `storyline_hint`: a few words naming the plot thread or theme this segment belongs to.
- `confidence`: 0 to 1, how sure you are about the boundaries and fields.

Every emotion field must use this list and nothing else: joy, trust, fear, surprise, sadness, disgust, anger, anticipation, suspense, curiosity, inspiration, amusement.

## Worked example 1 (fiction): one visit = one segment, with a nested flashback

> [P0101.S1] The bell rang and Marta showed the inspector in. [P0101.S2] He took the offered chair and laid his hat on the table. … [P0108.S4] Ten years ago, in this same kitchen, she had thrown a cup at the wall beside his head. [P0108.S5] He had laughed then, and she had not spoken to him for a month. … [P0115.S2] At the door the inspector turned and named a price. [P0115.S3] Then he was gone.

The inspector's whole visit — arrival, small talk, questioning, the offer, his leaving — is ONE segment (c01-01, P0101.S1 to P0115.S3, mode `scene`, kind `scene`, time_frame `present`, narrator "omniscient", narrative_level 0), even though the conversation moves through several topics: the place, the time and the people on scene never change. Inside it one two-sentence flashback (c01-02, P0108.S4 to P0108.S5, `parent_local_id` "c01-01", kind `flashback`, time_frame `past`, narrator "omniscient", narrative_level 0, intensity ~6, valence -3, dominant `anger`, reader feels `curiosity`).

## Worked example 2 (fiction): a chunk deep inside a told story

> The READ-ONLY context shows Brunner saying: "Sit down, and I will tell you how I came to this island." The chunk itself is Brunner's first-person account of the shipwreck and the years that followed.

No nesting is possible — the telling began before this chunk and does not end in it. The chunk's segments are ordinary top-level segments (new segment only at a change of place, a time jump, or a change of the people on scene within the told story), each with narrator "Brunner" and narrative_level 1.

## Worked example 3 (expository): a whole anecdote, then its lesson

> [P0201.S1] When I was nine, my best friend's father made my friend and me an offer. … (the offer, the weeks of work for ten cents an hour, the anger, the confrontation in his office) … [P0214.S3] "Good," he said, "because the sooner you stop needing a paycheck, the sooner you'll be rich." [P0215.S1] This is the first lesson: the poor and the middle class work for money. [P0215.S2] The rich have money work for them.

Two sibling segments. The WHOLE anecdote — offer, work, anger, confrontation, resolution — is one segment (c02-01, P0201.S1 to P0214.S3, mode `scene`, kind `anecdote`, time_frame `past`, narrator "Narrator" — or his name if the text gives it — narrative_level 0, intensity ~5, valence +1, dominant `anticipation`, reader feels `curiosity`), not one segment per step. Then the lesson drawn from it (c02-02, P0215.S1 to P0215.S2, mode `reflection`, kind `lesson`, time_frame `present`, intensity ~4, valence +1, dominant `inspiration`, reader feels `inspiration`).

---BLOCK narrative_fiction---
This book is narrative fiction. Typical segment kinds: scene, flashback, dream, letter; use flash_forward and story_within_story when the text clearly does that.
Segments usually run 300 to 3,000 words, about 3 to 10 per chapter. A whole visit, meal, journey or conversation is one segment; topic changes inside it are beats, not boundaries.
Intensity anchors: 1 = routine, flat, informational. 3 = mild feeling. 5 = clear emotional charge (worry, warmth, an argument). 7 = strong (fear, grief, confrontation, a reveal). 10 = extreme (life or death, devastating loss, the climax).
---BLOCK memoir---
This book is a memoir or biography: real people, told as a story. Typical segment kinds: scene, flashback; use narrative_mode reflection for the narrator's commentary. People are usually real_person, author or narrator.
Segments usually run 300 to 3,000 words, about 3 to 10 per chapter. A whole episode — one visit, one job, one argument — is one segment; topic changes inside it are beats, not boundaries.
Intensity anchors: 1 = routine, flat, informational. 3 = mild feeling. 5 = clear emotional charge (worry, warmth, an argument). 7 = strong (fear, grief, confrontation, a reveal). 10 = extreme (life or death, devastating loss, the climax).
---BLOCK expository---
This book is expository non-fiction: it teaches or argues. One segment = one whole anecdote, or one whole argument with its examples; consecutive paragraphs developing the same idea stay together. The lesson drawn from an anecdote may be its own segment. Typical segment kinds: anecdote, lesson, argument, example. People are usually real_person, author or persona.
Segments usually run 200 to 1,500 words.
Intensity anchors: 1 = neutral definition or instruction. 5 = a vivid personal story or a strong opinion. 10 = a personal crisis or a provocative core claim.
---BLOCK collection---
This book is a collection of self-contained stories. Never let a segment cross from one story into the next. Typical segment kinds: scene, flashback, dream, letter.
Segments usually run 300 to 3,000 words, about 3 to 10 per story. A whole visit, meal, journey or conversation is one segment; topic changes inside it are beats, not boundaries.
Intensity anchors: 1 = routine, flat, informational. 3 = mild feeling. 5 = clear emotional charge (worry, warmth, an argument). 7 = strong (fear, grief, confrontation, a reveal). 10 = extreme (life or death, devastating loss, the climax).
---BLOCK play---
This book is a play: speaker-labelled dialogue with stage directions. Typical segment kind: scene (one scene per place and set of speakers). Speaker labels name the characters on_scene. The playwright's scene is usually the segment; do not split it at topic changes.
Intensity anchors: 1 = routine, flat, informational. 3 = mild feeling. 5 = clear emotional charge (worry, warmth, an argument). 7 = strong (fear, grief, confrontation, a reveal). 10 = extreme (life or death, devastating loss, the climax).
---USER---
Book title: {{title}}
Profile: {{profile}}

{{profile_block}}

{{context}}

Split this chunk (id `{{chunk_id}}`) into segments. Each sentence is prefixed with its ID in brackets; `<<CHAPTER ...>>` and `<<BREAK>>` lines are markers, not sentences. Prefer few, large segments: split only at a change of place, a time jump, or a change of the people on scene.

---
{{text}}
---

Reply with JSON: {"segments": [...]} using the fields defined in the instructions, segments in reading order.
