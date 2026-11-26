Decision question for storyline assignment (words lazy only). One call per
segment: the shared input lists the threads (T1, T2, ...) with name and
description, then the segment's own text (the sentences of segments nested in
it are left out). One choice question; code adds the threads as options.
`other` is the catch-all: code then gives the segment its best real thread.
The second option above `decision.thresholds.secondary` becomes the secondary
storyline. v3: the segment is judged by its text, not by a summary (words
lazy writes no summaries in the main run).

---BLOCK thread---
kind: choice
catch_all: other
text: >
  Which thread does the passage of segment {{segment}} (at position
  {{position}} of the book), given above, belong to? Choose the thread its
  events, people and concerns fit best.
options:
  other: the passage fits none of the listed threads
