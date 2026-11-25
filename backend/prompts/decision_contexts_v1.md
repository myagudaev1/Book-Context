Decision questions of the decision segmenter (engine gemini_hybrid, segmenter
decision). A context (CLAUDE.md 2.1) is a stretch where the place, the time,
the people present and the action (or, in non-fiction, the idea) stay the same.
Paragraphs and chapters are hints in the input, never the unit of a decision.

Pass 1, per sentence of a window: `change` and `voice`. Pass 2, per group of
draft contexts: `same` for neighbours and `split` for each draft. Pass 3, per
group of final contexts: `nest` and `kind`, then `back` for contexts that may
return to an earlier one. The model never sees the question keys or the other
questions, so every question names its sentences, drafts or contexts by ID.

Blocks without `kind` are word lists that code inserts: `action_by_profile`
fills {{action}}, and `kinds_by_profile` limits the `kind` options.

---BLOCK action_by_profile---
narrative_fiction: the same action or activity
memoir: the same action or activity
collection: the same action or activity, in the same story
play: the same action, in the same scene
expository: the same idea, argument, example or anecdote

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
  Does sentence {{cur}} continue the same context as sentence {{prev}} (same
  place, same time, same people present, {{action}})? If not, what changes
  first?
options:
  same: the same context goes on
  place: the place changes
  time: time jumps (later, earlier, "the next morning")
  people: the set of people present changes
  action: a new action, idea, argument or anecdote begins
  embed_start: a flashback, dream, letter or story told by a character begins
  embed_end: such a passage ends and an earlier context resumes

---BLOCK voice---
kind: yes_no
text: >
  Is sentence {{cur}} told by a different narrator than sentence {{prev}}
  (for example a character starts telling their own story, or a letter by
  another person begins)?

---BLOCK same---
kind: yes_no
text: >
  Are draft {{a}} and draft {{b}} one continuous context, with the same place,
  the same time, the same people present and {{action}}?

---BLOCK split---
kind: yes_no
text: >
  Does draft {{a}} contain more than one context, that is a change of place,
  time, people present or {{action_change}} somewhere inside it?

---BLOCK nest---
kind: choice
exhaustive: true
text: >
  How does context {{c}} relate to the context just before it, {{prev}}?
options:
  continues: the same line of the story or argument goes on
  inside: a flashback, dream, letter or story told by a character, inside the context just before
  returns: the text returns to an earlier context after such a passage ends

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
