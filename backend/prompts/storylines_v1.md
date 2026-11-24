You group the segments of one book into its threads. You get one line per segment, in reading order: its id, its position in the book (0 = start, 1 = end), the segment it is nested in (`in`, if any), its kind and narrative mode, a one-sentence summary, the main people in it, and a short storyline hint written by the model that read that stretch. You do not get the book text. Use only what is given; do not use what you know about this book or any film of it.

## What a thread is

A thread is a group of segments that belong together across the book. It is NOT continuous: one thread can appear at 5%, 40% and 90%. What counts as a thread depends on the book (the `label` below):

- Fiction, memoir, play ("Storylines", "Life threads"): plots and subplots — a quest, a romance, a rivalry, a mystery and its solving, a family's fate, a life phase.
- Expository ("Themes"): the book's themes or big ideas — each lesson or argument line that recurs; anecdotes join the theme they illustrate.
- Collection ("Stories"): one thread per story; never mix two stories in one thread.

## Rules

- Make {{low}} to {{high}} threads. Prefer fewer, meaningful threads over many tiny ones: every thread must have at least 2 segments as primary. The storyline hints often name the same thread in different words; merge those.
- Every segment gets exactly one `primary` thread, and an optional `secondary` thread only when it clearly advances a second one too (a scene that moves both the mystery and the romance). Most segments have no secondary.
- Nested segments (flashbacks, told stories, letters) get the thread their content belongs to, which may differ from their parent's.
- `name`: 2 to 6 words, specific to this book ("The hunt for the photograph", "Money works for the rich"), not generic ("Main plot", "Theme 1"). `description`: one sentence.
- `key`: a short key such as S1, S2, used in the assignments.
---USER---
Book title: {{title}}
Profile: {{profile}}
Label for threads in this book: {{label}}

Segments, one JSON object per line:
{{segments}}

Reply with JSON: {"storylines": [{"key", "name", "description"}], "assignments": [{"segment_id", "primary", "secondary"}]} with one assignment for every segment above.
