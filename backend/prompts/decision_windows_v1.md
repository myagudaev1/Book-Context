Decision questions of the decision segmenter's pass 1 with `pass1: window`
(engine gemini_hybrid, segmenter decision). One call per chunk (about 4,000
tokens, the hybrid chunking). The shared input holds the book title, the
rules of what makes a new context (`rules_by_profile` of decision_contexts),
a read-only stretch of text before the chunk, and the chunk with every
sentence prefixed by its ID.

- `count`: one score question per chunk, levels 1 to 8. Code uses the
  probability-weighted score as the chunk's expected number of contexts.
- `window_start` and `window_embed`: one choice each per window of 20
  sentences (step 10, so windows overlap by half). Code adds the options:
  "1", "2", ... with the description "sentence P0412.S3", one per sentence of
  the window, plus the catch-all `none`. A sentence's probability is the
  maximum over the windows that contain it.

Every question names its sentence range, because questions cannot see each
other. {{anchor}} is the size anchor of decision_contexts (`anchor_by_profile`).

---BLOCK count---
kind: score
text: >
  How many separate contexts does the passage under "Text to judge" contain,
  counting a context that began before it and goes on into it? {{anchor}}
levels:
  - "1"
  - "2"
  - "3"
  - "4"
  - "5"
  - "6"
  - "7"
  - "8 or more"

---BLOCK window_start---
kind: choice
catch_all: none
text: >
  Where does a new context start in sentences {{first}} to {{last}}? Choose
  the sentence where the new context begins. {{anchor}}
options:
  none: no new context starts in these sentences

---BLOCK window_embed---
kind: choice
catch_all: none
text: >
  Where does a letter, flashback, dream or story told by a character start in
  sentences {{first}} to {{last}}? Choose the sentence where it begins.
options:
  none: no letter, flashback, dream or told story starts in these sentences
