Decision question for the front and back matter check (engine gemini_hybrid).
The shared input holds the book title and one labelled excerpt per candidate
section (S1, S2, ...). One yes/no question per section. Answers above
`decision.thresholds.front_matter` remove the section.

---BLOCK is_matter---
kind: yes_no
text: >
  Is section {{label}} front matter or back matter, that is publishing
  apparatus rather than the book's own content? Front or back matter means a
  cover or title page, copyright or legal page, table of contents, dedication,
  stand-alone epigraph page, acknowledgments, about the author, praise quotes,
  list of other books by the author, an excerpt or preview of a different
  book, publisher advertisement or newsletter signup, index, bibliography,
  endnotes, glossary or transcriber's notes. The book's own content means any
  chapter, story, prologue, epilogue, introduction, preface or foreword, an
  author's note that discusses the book's substance, or an appendix with
  substantive material. Judge only from the excerpt of section {{label}}.
