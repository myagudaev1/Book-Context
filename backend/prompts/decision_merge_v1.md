Decision question for the character merge (engine gemini_hybrid). The shared
input lists every distinct name found in the book, one per line, with a label
(C001, C002, ...), its aliases, its type, how many segments it appears in and
the summaries of the first two segments where it appears. Code proposes the
candidate pairs; one yes/no question per pair. Answers above
`decision.thresholds.same_character` are joined in code (union-find).

---BLOCK same---
kind: yes_no
text: >
  Are entry {{a}} ('{{name_a}}') and entry {{b}} ('{{name_b}}') two names for
  the same person or entity in this book? Answer yes only if the listed names,
  aliases and summaries show they are one and the same individual (or the same
  group or animal). Different people who merely share a surname, a first name,
  a role or a title, such as parent and child, siblings, spouses or two
  different doctors, are not the same.
