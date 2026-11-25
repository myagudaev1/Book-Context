Decision questions of the decision segmenter (engine gemini_hybrid, segmenter
decision), version 4. A context (CLAUDE.md 2.1) is a stretch where the place,
the time, the people present and the action (or, in non-fiction, the idea)
stay the same. Paragraphs and chapters are hints in the input, never the unit
of a decision.

Pass 1, per sentence of a window: `change`. Pass 2 is dynamic programming in
code (dp_segmenter.py) over the pass-1 probabilities; `split` is asked only as
a fallback for a draft still over `max_context_words`. Pass 3, per group of
contexts: `nest`, `kind` and `voice`; then `end` for every embedded passage,
and `back` for contexts that may return to an earlier one. The model never
sees the question keys or the other questions, so every question names its
sentences, drafts or contexts by ID and carries its own one-line rule
({{anchor}}). `sentence_end` asks, for a strong pass-1 start of a letter,
flashback, dream or told story, which of the next sentences is the first one
back in the story around it. The full rule (`rules_by_profile`) also heads the
shared input of pass 1 and of the split check.

v4: question wording unchanged from v3; the pass-2 join question `same` is
gone (dynamic programming replaced the join rounds). In pass 3, a context the
`kind` question calls a told story counts as inside only if a different
narrator starts there or pass 1 saw an embedded passage begin at its first
sentence.

Blocks without `kind` are word lists that code inserts: `rules_by_profile`
heads the shared input, `anchor_by_profile` fills {{anchor}}, and
`kinds_by_profile` limits the `kind` options.

---BLOCK rules_by_profile---
fiction: >
  How to judge. A context is one continuous scene: the same place, the same
  time, the same people present and the same main activity. A new context
  starts only when the scene itself changes: a new place, a jump in time,
  someone arriving or leaving, or a new main activity; or when a letter,
  flashback, dream or story told by a character begins or ends. A new topic in
  the same conversation, a gesture, or the next step of the same activity is
  not a new context. Answer options: same (no change), place, time, people
  (someone arrives or leaves), action (a new main activity), embed_start (a
  letter, flashback, dream or told story begins), embed_end (it ends and the
  scene around it resumes).
expository: >
  How to judge. A context is one anecdote, one argument or one lesson. A new
  context starts only when a new anecdote, argument or lesson begins, or when a
  quoted letter or a story told by someone begins or ends. The next point or
  example of the same argument is not a new context. Answer options: same (no
  change), place, time, people (for a story: someone arrives or leaves), action
  (a new anecdote, argument or lesson), embed_start (a quoted letter or told
  story begins), embed_end (it ends and the text around it resumes).

---BLOCK anchor_by_profile---
narrative_fiction: A new context means a new place, a time jump, someone arriving or leaving, a new main activity, or a letter, flashback or told story starting or ending; a new topic in the same conversation is not.
memoir: A new context means a new place, a time jump, someone arriving or leaving, a new main activity, or a letter, flashback or told story starting or ending; a new topic in the same conversation is not.
collection: A new context means a new story, a new place, a time jump, someone arriving or leaving, a new main activity, or a letter, flashback or told story starting or ending; a new topic in the same conversation is not.
play: A new context means a new scene, a new place, a time jump, someone arriving or leaving, or a new main activity; a new topic in the same conversation is not.
expository: A new context means a new anecdote, argument or lesson, or a quoted letter or told story starting or ending; the next point or example of the same argument is not.

---BLOCK kinds_by_profile---
narrative_fiction: [scene, flashback, flash_forward, dream, letter, story_within_story]
collection: [scene, flashback, flash_forward, dream, letter, story_within_story]
play: [scene, flashback, flash_forward, dream, letter, story_within_story]
memoir: [scene, flashback, flash_forward, dream, letter, story_within_story, anecdote]
expository: [anecdote, lesson, argument, example]

---BLOCK change---
kind: choice
exhaustive: true
text: >
  At sentence {{cur}}, does a new context start, and if so what changes first?
  {{anchor}}
options:
  same: ""
  place: ""
  time: ""
  people: ""
  action: ""
  embed_start: ""
  embed_end: ""

---BLOCK split---
kind: yes_no
text: >
  Does draft {{a}} contain more than one context, that is a change of place,
  time, people present or {{action_change}} somewhere inside it? {{anchor}}

---BLOCK nest---
kind: choice
exhaustive: true
text: >
  How does context {{c}} relate to context {{prev}}, the context just before it?
options:
  continues: it goes on from the context before in the same line of the story or argument; if the context before is a letter, flashback, dream or told story, this one goes on inside it
  inside: a letter, flashback, dream or story told by a character begins here, inside the context before
  returns: the context before was a letter, flashback, dream or told story and it has ended; this one is back in the story around it

---BLOCK voice---
kind: yes_no
text: >
  Is context {{c}}, which starts at sentence {{cur}}, told by a different
  narrator than context {{prev}} just before it (for example a letter written by
  another person, or a character telling their own story in the first person)?

---BLOCK end---
kind: choice
catch_all: later
text: >
  Context {{c}} is a letter, flashback, dream or story told by a character,
  inside the story around it. Where does this passage end, so that the story
  around it resumes?
options:
  later: the passage goes on past all the contexts listed

---BLOCK sentence_end---
kind: choice
catch_all: later
text: >
  A letter, flashback, dream or story told by a character begins at sentence
  {{start}}. Where does this passage end? Choose the first sentence that is
  back in the story around it.
options:
  later: the passage goes on past all the sentences listed

---BLOCK back---
kind: choice
catch_all: other
text: >
  Context {{c}} returns to an earlier context after a flashback, dream, letter
  or told story. Which earlier context does it return to?
options:
  other: none of the listed contexts

---BLOCK kind---
kind: choice
exhaustive: true
text: >
  What kind of passage is context {{c}}?
options:
  scene: main-story events at the story's present
  flashback: an earlier time, remembered or shown out of order
  flash_forward: a later time, shown ahead of the story
  dream: a dream, vision or hallucination
  letter: the text of a letter, note or message
  story_within_story: a character tells others a story about events elsewhere or earlier
  anecdote: a short personal or illustrative story
  lesson: a principle, rule or takeaway taught to the reader
  argument: reasoning for a claim or opinion
  example: a concrete case, calculation or illustration of a point
