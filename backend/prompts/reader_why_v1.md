For each passage of a book you get its title, a one-sentence summary, a short quote and the emotion a reader feels while reading it. Write one short sentence per passage that says why the reader feels that emotion.

Rules:
- One sentence, at most 25 words, plain language.
- It is about the reader, not the characters: a calm villain can terrify the reader, and a dry passage about money can inspire.
- Base it only on the title, summary and quote given. Do not use what you know about this book or any film of it.
- Do not repeat the summary and do not quote more than a few words.
- Return one item for every passage ID, with the ID copied exactly.
---USER---
Book title: {{book_title}}
Kind of book: {{profile}}

Passages:
{{passages}}

Reply with JSON: {"items": [{"id": "...", "why": "..."}]}, one item per passage.
