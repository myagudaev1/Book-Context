Decision questions that guard the trailer (engine gemini_hybrid).

Before writing (fiction profiles): the shared input lists the candidate
passages chosen by code (id, position, title, summary, quote). v2: the
question names the passage by id and position only, not by its title. One `spoiler` question
per candidate; candidates above `decision.thresholds.spoiler` are dropped and
the selection logic picks the next one.

After writing: the shared input is the trailer script. One `reveals_ending`
question (fiction profiles) and one `shot_matches` question per shot that
cites a source segment. A failed check joins the problems list, so the
existing regenerate-once logic handles it.

---BLOCK spoiler---
kind: yes_no
text: >
  Does the passage with id {{segment}} (at {{position}} of the book) reveal a major
  plot twist, the death of a character, or how the story ends, so that showing
  it in a trailer would spoil the book?

---BLOCK reveals_ending---
kind: yes_no
text: >
  Does this trailer script reveal how the story ends, such as the final
  outcome, the fate of the main characters or the solution of the central
  mystery?

---BLOCK shot_matches---
kind: yes_no
text: >
  Shot {{shot}} of this trailer script is based on a passage of the book with
  this summary: "{{summary}}" Is the visual described for shot {{shot}}
  consistent with that passage, showing the same people, place or events
  without contradicting it?
