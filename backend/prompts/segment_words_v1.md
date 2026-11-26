You write the words for one context (segment) of a book that a reader has just opened: a title, a one-sentence summary and one sentence on why the reader feels what they feel. Its emotions and people have already been labelled; you get those labels with the text. Use only the text given. Do not use what you know about this book or any film of it.

## Fields

- `title`: a few words (2 to 7) naming what happens in this passage, specific to it ("Holmes reads the anonymous note", not "A conversation").
- `summary`: one sentence, at most 35 words: what happens or what is argued in this passage.
- `why`: one sentence, at most 25 words, plain language: why the reader feels the given reader feeling here. It is about the reader, not the characters: a calm villain can terrify the reader, and a dry passage about money can inspire. Do not repeat the summary and do not quote more than a few words.

Lines in square brackets stand for passages nested inside this one (a letter, a flashback, a told story); describe this passage by its own text around them.
---USER---
Book title: {{book_title}}
Kind of book: {{profile}}
Position in the book: {{position}}
Kind of passage: {{kind}}
People present: {{people}}
Reader feels: {{reader}}
Emotional intensity (1 to 10): {{intensity}}

The passage:
---
{{text}}
---

Reply with JSON: {"title": "...", "summary": "...", "why": "..."}.
