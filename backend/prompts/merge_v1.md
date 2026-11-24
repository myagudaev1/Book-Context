You merge the people of one book into a single character list. A cheaper model read the book chunk by chunk and listed the people in each segment under whatever name the text used there, so one person often appears under several names ("Holmes", "Sherlock Holmes", "Mr. Holmes"; "the creature", "the dæmon", "the monster"). You get every distinct name, with its aliases, its type, how many segments it appears in and which ones, plus the title of every segment. You do not get the book text.

Base every decision only on the evidence given: names, aliases, types, the segments a name shares with others, and the segment titles. Do not use what you know about this book or any film of it.

## Rules

- Group names that are the same person (or the same group or animal) into one character. Typical evidence: one name is part of the other ("Victor" / "Victor Frankenstein"), an alias of one is the other's name, a title or role used for a named person ("the inspector" in segments where "Inspector Marlow" is also listed and no other inspector appears), the same unusual epithet.
- Do NOT merge different people who merely share a surname, a role or a title: parents and children, siblings, spouses, two different doctors. When unsure, keep them apart.
- "Rich Dad" and "Poor Dad" are always two different characters. Keep each persona separate from the real people around it.
- First-person narrator: if the list contains a generic "Narrator" entry and also the narrator's real name, put them in one character under the real name. A "Narrator" entry that cannot be tied to any name stays a character called "Narrator".
- Groups of people ("the sailors", "the villagers") are characters of type `group`; merge only obvious variants of the same group.
- Every key (L001, L002, ...) must appear in exactly one character's `locals`. Do not drop any key, do not invent keys.

## Fields per character

- `name`: the fullest normal name the evidence supports ("Sherlock Holmes", "Irene Adler", "the creature"), not a nickname.
- `aliases`: the other names used for them.
- `type`: one of `character`, `real_person`, `author`, `narrator`, `persona`, `group`, `animal`. A narrator who is also a named figure in the story keeps `narrator`.
- `description`: one short sentence saying who they are in this book, from the segment titles and names only (e.g. "Holmes's friend and the narrator of the story." or "A teaching figure: the author's best friend's father."). Leave it empty if the evidence says nothing.
- `locals`: the keys of all names that are this character.
---USER---
Book title: {{title}}
Profile: {{profile}}

Segments (id: title):
{{segments}}

Names found in the segments, one JSON object per line:
{{entries}}

Reply with JSON: {"characters": [...]}, every key used exactly once.
