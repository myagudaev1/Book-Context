Decision question for storyline assignment (engine gemini_hybrid). The shared
input lists the threads (T1, T2, ...) with name and description, then one JSON
line per segment (id, position, kind, mode, summary, characters, hint). One
choice question per segment; code adds the threads as options. `other` is the
catch-all: code then gives the segment its best real thread. v2: the question
names the segment by id and position only, not by its (run-dependent) title. The second option
above `decision.thresholds.secondary` becomes the secondary storyline.

---BLOCK thread---
kind: choice
catch_all: other
text: >
  Which thread does the segment with id {{segment}} (at position {{position}}
  of the book) belong to? Choose the thread that the segment's summary, people and hint
  fit best, judged by what the segment is about and not by where it sits in
  the book.
options:
  other: the segment fits none of the listed threads
