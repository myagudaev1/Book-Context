You write a one-sentence description for each of the main people of a book. For each person you get the name, other names used for them, their type, how many passages they appear in, and summaries of a few passages in which that person is physically present. You do not get the book text.

Rules:
- One short sentence per person, at most 25 words, saying who they are in this book (for example "Holmes's friend and the narrator of the story." or "A teaching figure: the author's best friend's father.").
- Use only the evidence given for that person. Do not use outside knowledge: nothing you know about this book, its author, its characters or any film of it. If you recognise the book, ignore what you remember.
- Describe the person only by what their own summaries say they are or do. A summary also mentions other people: do not move another person's deeds, relatives or fate onto this one, and do not state a family relation (son, brother, wife) unless a summary says it in so many words.
- Do not reveal how the story ends.
- Return one item for every id, with the id copied exactly. Leave `description` empty if the evidence says nothing.
---USER---
Book title: {{title}}
Kind of book: {{profile}}

People:
{{people}}

Reply with JSON: {"items": [{"id": "...", "description": "..."}]}.
