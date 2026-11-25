Decision questions for one segment (engine gemini_hybrid). One call per
segment. The shared input holds the book title, the segment title and the
segment's own sentences, each prefixed with its number within the segment. The model sees
neither the question keys nor the other questions, so every question names the
passage by its title and, where needed, the character it is about.

Blocks without `kind` are option lists that code adds to several questions:
`emotions` (the fixed list of CLAUDE.md 2.5) and `kinds_by_profile`.

v2: token diet. Sentences are numbered from 1 inside the segment and the
evidence options are those numbers with no description (the text is already in
the shared input; code maps the number back to the sentence ID). The
per-character questions are short and their emotion options carry no
descriptions (the two passage-level emotion questions keep them).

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
  How emotionally charged is the passage titled "{{title}}"? A passage with a
  quiet start and a stormy end is rated by its strongest stretch.
levels:
  - "1: routine, flat, informational"
  - "2: a faint trace of feeling"
  - "3: mild feeling"
  - "4: noticeable feeling, more than mild"
  - "5: clear emotional charge (worry, warmth, an argument)"
  - "6: heightened emotion, more than a clear charge but not yet strong"
  - "7: strong emotion (fear, grief, confrontation, a reveal)"
  - "8: very strong emotion, close to overwhelming"
  - "9: near extreme, a crisis at its height"
  - "10: extreme (life or death, devastating loss, the climax)"

---BLOCK intensity_expository---
kind: score
text: >
  How emotionally charged is the passage titled "{{title}}" of this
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
  How negative or positive does the passage titled "{{title}}" feel overall?
levels:
  - "-5: despair or horror"
  - "-4: very negative (grief, terror, cruelty)"
  - "-3: clearly negative (fear, anger, sorrow)"
  - "-2: somewhat negative (worry, unease, disappointment)"
  - "-1: slightly negative"
  - "0: neutral or evenly mixed"
  - "+1: slightly positive"
  - "+2: somewhat positive (comfort, interest, mild hope)"
  - "+3: clearly positive (warmth, success, relief)"
  - "+4: very positive (love, delight, victory)"
  - "+5: joy or triumph"

---BLOCK dominant_emotion---
kind: choice
exhaustive: true
text: >
  Which emotion is the main one present in the passage titled "{{title}}",
  in its text and in the people in it?

---BLOCK reader_feeling---
kind: choice
exhaustive: true
text: >
  Which emotion does a reader most likely feel while reading the passage
  titled "{{title}}"? This is about the reader, not about the characters: a
  calm villain can frighten the reader, and a dry passage about money can
  inspire the reader.

---BLOCK narrative_mode---
kind: choice
exhaustive: true
text: >
  In which narrative mode is the passage titled "{{title}}" mostly written?
options:
  scene: events and dialogue shown roughly in real time
  summary: time is compressed, events are told quickly ("three years passed")
  description: describes a setting or a person, with little action
  reflection: commentary, thoughts or argument by the narrator or author

---BLOCK kind---
kind: choice
exhaustive: true
text: >
  What kind of passage is the one titled "{{title}}"?
options:
  scene: events of the main story at the story's present time, including a narrator's own running account or journal of them
  flashback: an earlier time, remembered or shown out of order
  flash_forward: a later time, shown ahead of the main story
  dream: a dream, vision or hallucination
  letter: the quoted text of a letter, note or message that one character sends to or reads from another
  story_within_story: a character tells other characters a story about events elsewhere or earlier
  anecdote: a short personal or illustrative story inside a non-fiction or life narrative
  lesson: a principle, rule or takeaway stated to teach the reader
  argument: reasoning that argues for a claim or opinion
  example: a concrete case, calculation or illustration of a point

---BLOCK time_frame---
kind: choice
exhaustive: true
text: >
  When do the events of the passage titled "{{title}}" take place, relative
  to the main line of the book's narrative?
options:
  present: at the current time of the main narrative
  past: earlier than the main narrative (memories, history, a told story)
  future: later than the main narrative
  imagined: not real events (a dream, fantasy, hypothesis or plan)

---BLOCK presence---
kind: choice
catch_all: absent
text: How is {{who}} involved in the passage "{{title}}"?
options:
  on_scene: physically present in the events (a narrator taking part counts)
  mentioned: only talked or thought about
  remote: takes part by letter, phone or message
  absent: not in this passage at all

---BLOCK role---
kind: choice
exhaustive: true
text: Is {{who}} a main or a supporting figure in the passage "{{title}}"?
options:
  main: ""
  supporting: ""

---BLOCK character_emotion---
kind: choice
catch_all: no_clear_emotion
text: Which emotion does {{who}} feel in the passage "{{title}}"?
options:
  no_clear_emotion: no clear feeling shown

---BLOCK evidence---
kind: choice
exhaustive: true
text: >
  Which single sentence of the passage titled "{{title}}" best shows its key
  event and its emotional core, so that it could be quoted to represent the
  passage? Each option is the number of one sentence, as printed in brackets
  in front of that sentence.
