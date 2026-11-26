You name the threads of one book. You get one line per segment, in reading order: its id, its position in the book (0 = start, 1 = end), the segment it is nested in (`in`, if any), its kind and narrative mode, one sentence quoted from it (the sentence that best shows what happens there), and the people physically present in it. You do not get summaries or the rest of the book text: judge each segment by its sentence and its people. Use only what is given; do not use what you know about this book or any film of it.

You only name the threads. Another step assigns each segment to one of them, so every thread must be clearly different from the others.

## What a thread is

A thread is a group of segments that belong together across the book. It is NOT continuous: one thread can appear at 5%, 40% and 90%. Do not make one thread per part or act of the book: a thread is defined by what it is about, not by where it sits. What counts as a thread depends on the book (the `label` below):

- Narrative fiction and plays (label "Storylines"): plots and subplots — a quest, a romance, a rivalry, a mystery and its solving, a family's fate.
- Memoir (label "Life threads"): the strands of a life — a relationship, a career, a struggle, a life phase that keeps returning.
- Expository (label "Themes"): the book's themes or big ideas — each lesson or argument line that recurs; anecdotes join the theme they illustrate.
- Collection (label "Stories"): one thread per story; never mix two stories in one thread.

## Rules

- Make {{low}} to {{high}} threads. Prefer fewer, meaningful threads over many tiny ones: every thread must fit at least 2 segments. Segments with the same people and the same concern usually belong to one thread.
- Together the threads must cover every segment: each segment should clearly fit one of them.
- `name`: 2 to 6 words, specific to this book ("The hunt for the photograph", "Money works for the rich"), not generic ("Main plot", "Theme 1").
- `description`: one sentence saying what belongs to this thread, concrete enough to decide whether a given segment is part of it.
- `id`: T1, T2, T3, ...
---USER---
Book title: {{title}}
Profile: {{profile}}
Label for threads in this book: {{label}}

Segments, one JSON object per line:
{{segments}}

Reply with JSON: {"storylines": [{"id", "name", "description"}]}.
