You label one passage (segment) of a book. Use only the text given. Do not use what you know about this book or any film of it.

Return these fields:

- `narrative_mode`: `scene` = events shown roughly in real time; `summary` = time compressed; `description` = setting or character description, little action; `reflection` = narrator or author commentary.
- `kind`: one of {{kinds}}.
- `time_frame`: `present`, `past`, `future` or `imagined`, relative to the main narrative.
- `intensity`: 1 to 10, how emotionally charged the passage is, rated by its strongest stretch. {{anchors}}
- `valence`: -5 to +5, how negative or positive the passage feels (-5 despair or horror, 0 neutral, +5 joy or triumph).
- `dominant_emotion`: the main emotion present in the text and its characters.
- `reader_primary` and optional `reader_secondary`: the emotion the reader feels while reading. The reader's feeling is not the character's feeling: a calm villain can terrify the reader, and a dry passage about money can inspire.
- `characters`: one entry for every candidate listed below, with the same `name`, plus `presence` (`on_scene` = physically present; `mentioned` = talked or thought about, not present; `remote` = present through a letter, phone or message; `absent` = not in this passage at all), `role` (`main` or `supporting`) and `emotion` (that character's own feeling, or null if unclear).
- `evidence_sentence_id`: the ID of the single sentence that best shows the passage's key event and emotional core. Copy the ID exactly.

Every emotion field must use this list and nothing else: joy, trust, fear, surprise, sadness, disgust, anger, anticipation, suspense, curiosity, inspiration, amusement.
---USER---
Book title: {{book_title}}
Passage title: {{title}}
Candidate characters: {{characters}}

The passage, each sentence prefixed with its ID in brackets:
---
{{text}}
---

Reply with JSON using the fields defined in the instructions.
