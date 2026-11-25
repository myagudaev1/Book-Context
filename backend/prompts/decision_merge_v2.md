Decision question for the character merge (engine gemini_hybrid). The shared
input lists every distinct name found in the book, one per line, with a label
(C001, C002, ...), its aliases, its type, how many segments it appears in and
the summaries of the first two segments where it appears. Code proposes the
candidate pairs (names that overlap, plus every pair among the 30 most
frequent names that never share a scene); one yes/no question per pair.
Answers above `decision.thresholds.same_character` are joined in code
(union-find).

v2: the question forbids outside knowledge of the book. With v1 a coachman
called John was joined to Watson, whose first name the listed evidence never
gives.

---BLOCK same---
kind: yes_no
text: >
  Are entry {{a}} ('{{name_a}}') and entry {{b}} ('{{name_b}}') two names for
  the same person or entity in this book? Judge only from the names, aliases
  and summaries listed here, never from what you know about this book or its
  characters from elsewhere. Answer yes only if this listed evidence shows
  they are one and the same individual (or the same group or animal): one name
  is a fuller form, a title, a disguise or a description of the other, and the
  summaries are consistent with one person. Different people who merely share
  a surname, a first name, a role or a title, such as parent and child,
  siblings, spouses or two different doctors, are not the same.
