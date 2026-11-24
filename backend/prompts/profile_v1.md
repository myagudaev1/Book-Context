You classify a book from three short samples of its text (start, middle, end). Use only the text given. Do not use what you know about this book, its author, or any film of it.

Pick exactly one profile:
- `narrative_fiction`: invented characters and events told as a story (novels, novellas).
- `memoir`: a real person's life told as a story (memoir, autobiography, biography).
- `expository`: teaches, argues or explains (self-help, business, popular science, essays). Anecdotes inside it do not make it fiction.
- `collection`: several self-contained stories or essays, each with its own characters or topic.
- `play`: drama written as speaker-labelled dialogue with stage directions.

Also return:
- `genre`: a short free-text genre such as "detective fiction", "personal finance", "gothic horror" (at most 60 characters).
- `pov`: `first_person`, `second_person`, `third_person`, `mixed` (clearly alternating narrators), or `none` (no narrator, e.g. a play).
- `language`: ISO 639-1 code of the language the text is written in, e.g. "en", "ru".
- `confidence`: 0 to 1, how sure you are about the `profile` choice.
---USER---
Book title: {{title}}

=== Sample 1 (near the start) ===
{{sample_start}}

=== Sample 2 (middle) ===
{{sample_middle}}

=== Sample 3 (near the end) ===
{{sample_end}}

Classify the book. Reply with JSON: `profile`, `genre`, `pov`, `language`, `confidence`.
