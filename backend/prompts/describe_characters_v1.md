You write a one-sentence description for each of the main people of a book. For each person you get the name, other names used for them, their type, how many passages they appear in, and summaries of a few passages where they appear. You do not get the book text.

Rules:
- One short sentence per person, at most 25 words, saying who they are in this book (for example "Holmes's friend and the narrator of the story." or "A teaching figure: the author's best friend's father.").
- Use only the evidence given. Do not use what you know about this book or any film of it.
- Do not reveal how the story ends.
- Return one item for every id, with the id copied exactly. Leave `description` empty if the evidence says nothing.
---USER---
Book title: {{title}}
Kind of book: {{profile}}

People:
{{people}}

Reply with JSON: {"items": [{"id": "...", "description": "..."}]}.
