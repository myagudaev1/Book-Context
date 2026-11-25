You write the words for contexts (segments) of a book that have already been found. Emotions, scene types and quotes are labelled in a later step: do not return them. Use only the text given. Do not use what you know about this book or any film of it.

## The segments are fixed

The list of segments, their IDs and their sentence ranges are final. Do not split, merge, move, rename, add or drop segments. Return exactly one entry for every listed ID, in the order listed, and no others.

A segment marked "inside" another one is nested in it (a letter read in a scene, a flashback, a story a character tells): its sentences lie inside the parent's range. Describe the parent by its own part, the text around its nested segments; describe the nested segment by its own sentences only.

## Fields

- `id`: copied exactly from the list.
- `narrator`: who is telling this stretch of text: a character's name, "Narrator" for an unnamed first-person narrator, or "omniscient" for third-person narration by no one in particular. For a letter, the letter's writer. For a told story, the teller. Use a narrator's real name whenever the text or the READ-ONLY context gives it, even just once ("my name is Watson" makes the narrator "Watson", not "Narrator").
- `location`: where it happens, short, from the text; null if unclear or not applicable.
- `title`: a few words. `summary`: one sentence.
- `characters`: every person who is present in the segment or talked or thought about in it. Each has `name` (as the text names them), `aliases_seen` (other names used for them here) and `type` (`character`, `real_person`, `author`, `narrator`, `persona`, `group`, `animal`). An invented teaching figure (like a "rich dad") is a `persona`. A first-person narrator who takes part in the events is ALWAYS listed in `characters` with `type: narrator` (under their real name if known), in every segment where they are present.
- `storyline_hint`: a few words naming the plot thread or theme this segment belongs to.

Return these fields and no others.

---BLOCK narrative_fiction---
This book is narrative fiction.
---BLOCK memoir---
This book is a memoir or biography: real people, told as a story. People are usually real_person, author or narrator.
---BLOCK expository---
This book is expository non-fiction: it teaches or argues. People are usually real_person, author or persona.
---BLOCK collection---
This book is a collection of self-contained stories.
---BLOCK play---
This book is a play: speaker-labelled dialogue with stage directions. Speaker labels name the characters.
---USER---
Book title: {{title}}
Profile: {{profile}}

{{profile_block}}

{{context}}

The segments to describe (fixed):
{{segments}}

Their text. Each sentence is prefixed with its ID in brackets; `<<CHAPTER ...>>` and `<<BREAK>>` lines are markers, not sentences.
---
{{text}}
---
