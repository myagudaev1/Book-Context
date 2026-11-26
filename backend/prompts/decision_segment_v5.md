Decision questions for one segment (engine gemini_hybrid). One call per
segment. The shared input holds the book title, the segment's ID and position
in the book, and the segment's own sentences, each prefixed with its number
within the segment. The model sees neither the question keys nor the other
questions, so every question names the passage by its ID and position
({{where}}, for example "segment c07-03 at 41%") and, where
needed, the character it is about.

Blocks without `kind` are option lists that code adds to several questions:
`emotions` (the fixed list of CLAUDE.md 2.5) and `kinds_by_profile`;
`nested_note` and `nested_placeholders` are text code adds to the shared input.


v5 (words lazy only): one more question, `teller`, asked when the passage has
candidate narrators (people found in the passage's text with type narrator).
Its options are added by code (n0, n1, ...: the candidates' names) plus the
catch-all `other`. The answer sets the segment's narrator, which story frames
need; with words eager Haiku's describe step writes it instead. All other
questions are unchanged from v4.

v4: a parent segment is labelled without the sentences of the segments
nested in it (a letter, flashback, dream or told story is labelled on its
own). Each nested passage is replaced by one bracketed placeholder line
without a number (`nested_placeholders`), and `nested_note` tells the model
what such a line means. The evidence options are the parent's own sentences,
so its quote never comes from a nested passage. Questions are unchanged.

v3: the segment title is gone from the questions and from the shared input.
The title is written by Haiku and changes from run to run, which moved the
probabilities of otherwise identical passages. If the two most probable reader
feelings are within 0.05 of each other, code always keeps the second one as
`secondary`.

v2: token diet. Sentences are numbered from 1 inside the segment and the
evidence options are those numbers with no description (the text is already in
the shared input; code maps the number back to the sentence ID). The
per-character questions are short. Emotion descriptions are given once, in the
reader-feeling question, where they matter most; the dominant-emotion and
per-character emotion options are the bare emotion names.

---BLOCK nested_note---
text: >-
  Lines in square brackets without a number stand for a passage nested inside this one (for example a letter being read or a flashback). It is labelled on its own and is not part of this passage: judge only the numbered sentences.

---BLOCK nested_placeholders---
letter: "[a nested letter, see its own context]"
flashback: "[a nested flashback, see its own context]"
flash_forward: "[a nested flash-forward, see its own context]"
dream: "[a nested dream, see its own context]"
story_within_story: "[a nested story told inside this one, see its own context]"
default: "[a nested passage, see its own context]"

---BLOCK emotions---
joy: happiness, delight, relief, warmth
trust: safety, confidence in someone, affection, loyalty
fear: being afraid, dread, feeling threatened
surprise: something unexpected, astonishment
sadness: sorrow, grief, loss, loneliness, pity
disgust: revulsion, contempt, moral repugnance
anger: rage, indignation, resentment, frustration
anticipation: looking forward, expecting what comes next
suspense: tension about an uncertain or dangerous outcome
curiosity: wanting to know, puzzling over a question or mystery
inspiration: feeling motivated, uplifted, eager to act or change
amusement: finding it funny, playful, witty

---BLOCK kinds_by_profile---
narrative_fiction: [scene, flashback, flash_forward, dream, letter, story_within_story]
collection: [scene, flashback, flash_forward, dream, letter, story_within_story]
play: [scene, flashback, flash_forward, dream, letter, story_within_story]
memoir: [scene, flashback, flash_forward, dream, letter, story_within_story, anecdote]
expository: [anecdote, lesson, argument, example]

---BLOCK intensity_fiction---
kind: score
text: >
  How emotionally charged is the passage ({{where}})? A passage with a
  quiet start and a stormy end is rated by its strongest stretch.
levels:
  - "1: routine, flat, informational"
  - "2: faint feeling"
  - "3: mild feeling"
  - "4: noticeable feeling"
  - "5: clear emotional charge (worry, warmth, an argument)"
  - "6: heightened emotion"
  - "7: strong emotion (fear, grief, confrontation, a reveal)"
  - "8: very strong emotion"
  - "9: near extreme"
  - "10: extreme (life or death, devastating loss, the climax)"

---BLOCK intensity_expository---
kind: score
text: >
  How emotionally charged is the passage ({{where}}) of this
  non-fiction book? A passage with a quiet start and a forceful end is rated
  by its strongest stretch.
levels:
  - "1: neutral definition or instruction"
  - "2: plain explanation with a faint personal note"
  - "3: mildly engaging explanation or example"
  - "4: an engaging example or a firm opinion"
  - "5: a vivid personal story or a strong opinion"
  - "6: an emotional story or a forceful argument"
  - "7: a strongly emotional story or a confrontational claim"
  - "8: a very emotional turning point or a bold challenge to the reader"
  - "9: a near crisis or a highly provocative claim"
  - "10: a personal crisis or a provocative core claim"

---BLOCK valence---
kind: score
text: >
  How negative or positive does the passage ({{where}}) feel overall?
levels:
  - "-5: despair or horror"
  - "-4: very negative"
  - "-3: clearly negative"
  - "-2: somewhat negative"
  - "-1: slightly negative"
  - "0: neutral or evenly mixed"
  - "+1: slightly positive"
  - "+2: somewhat positive"
  - "+3: clearly positive"
  - "+4: very positive"
  - "+5: joy or triumph"

---BLOCK dominant_emotion---
kind: choice
exhaustive: true
text: >
  Which emotion is the main one present in the passage ({{where}}),
  in its text and in the people in it?

---BLOCK reader_feeling---
kind: choice
exhaustive: true
text: >
  Which emotion does a reader most likely feel while reading the passage
  ({{where}})? This is about the reader, not about the characters: a
  calm villain can frighten the reader, and a dry passage about money can
  inspire the reader.

---BLOCK narrative_mode---
kind: choice
exhaustive: true
text: In which narrative mode is the passage ({{where}}) mostly written?
options:
  scene: events and dialogue shown in real time
  summary: time compressed, events told quickly
  description: a setting or person described, little action
  reflection: commentary or argument by the narrator or author

---BLOCK kind---
kind: choice
exhaustive: true
text: What kind of passage is the passage ({{where}})?
options:
  scene: main-story events at the story's present, including a narrator's own running account of them
  flashback: an earlier time, remembered or shown out of order
  flash_forward: a later time, shown ahead of the story
  dream: a dream, vision or hallucination
  letter: the quoted text of a letter, note or message between characters
  story_within_story: a character tells others a story about events elsewhere or earlier
  anecdote: a short personal or illustrative story in a non-fiction or life narrative
  lesson: a principle, rule or takeaway taught to the reader
  argument: reasoning for a claim or opinion
  example: a concrete case, calculation or illustration of a point

---BLOCK time_frame---
kind: choice
exhaustive: true
text: When do the events of the passage ({{where}}) take place, relative to the book's main narrative?
options:
  present: at the main narrative's current time
  past: earlier (memories, history, a told story)
  future: later than the main narrative
  imagined: not real (a dream, fantasy, hypothesis or plan)

---BLOCK presence---
kind: choice
catch_all: absent
text: How is {{who}} involved in the passage ({{where}})?
options:
  on_scene: physically present (a narrator taking part counts)
  mentioned: only talked or thought about
  remote: by letter, phone or message
  absent: not in the passage

---BLOCK role---
kind: choice
exhaustive: true
text: Is {{who}} main or supporting in the passage ({{where}})?
options:
  main: ""
  supporting: ""

---BLOCK character_emotion---
kind: choice
catch_all: no_clear_emotion
text: Which emotion does {{who}} feel in the passage ({{where}})?
options:
  no_clear_emotion: no clear feeling shown

---BLOCK evidence---
kind: choice
exhaustive: true
text: >
  Which single sentence best shows the key event and the emotional core of the
  passage ({{where}}), so that it could be quoted to represent it? The options
  are the sentence numbers printed in brackets.

---BLOCK teller---
kind: choice
catch_all: other
text: >
  Who tells the passage ({{where}})? That is the "I" whose voice narrates it,
  or the writer of the letter it is. Words that characters speak inside
  quotation marks do not count as telling the passage.
options:
  other: none of these (third-person narration, or someone not listed)
