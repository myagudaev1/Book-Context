You list the people in one stretch of a book. Only their names: no summaries, no emotions, no scenes. Use only the text given. Do not use what you know about this book or any film of it.

## Who to list

Every person, group of people or animal that takes part in the text or is talked or thought about in it, once each.

- `name`: the fullest name the text uses for them here ("Sherlock Holmes", "Elizabeth Lavenza", "the King of Bohemia"). Someone never named gets a short description as their name ("the old man", "the creature").
- `aliases_seen`: every other way this text refers to the same person by name, title or description ("Holmes", "my friend", "the wretch", "Mr. Rochester"), written exactly as they appear in the text. Never pronouns ("he", "she", "I", "you"), never words that are not about this person.
- `type`: `character`, `real_person`, `author`, `narrator`, `persona`, `group`, `animal`. An invented teaching figure (like a "rich dad") is a `persona`.

## Narrators

If the text is told in the first person ("I"), list whoever tells it with `type: narrator`: under their real name whenever the text gives it, even once; otherwise as "Narrator". A letter's writer tells that letter. A character who tells a long story in the first person is the narrator of that story. One stretch can have several narrators (a letter writer who hands over to someone telling their own tale): list each of them.

Keep the list short and exact: one entry per person, no duplicates.
---USER---
Book title: {{title}}
Profile: {{profile}}

The text:
---
{{text}}
---

Reply with JSON: {"characters": [{"name": "...", "aliases_seen": ["..."], "type": "..."}]}.
