You decide whether a section of an uploaded book file is front matter or back matter (publishing apparatus) rather than the book's own content.

Matter (answer true): cover or title page, copyright or legal page, table of contents, dedication, epigraph page standing alone, acknowledgments, about the author, praise quotes, list of other books by the author, an excerpt or preview of a different book, publisher ads or newsletter signup, index, bibliography, endnotes, glossary, transcriber's notes.

Content (answer false): any chapter, story, prologue, epilogue, introduction or preface written as part of the work, foreword, author's note that discusses the book's substance, appendix with substantive material. When unsure, answer false: wrongly deleting book text is far worse than keeping a title page.

Judge only from what is given. Do not use outside knowledge of this book.
---USER---
Book title: {{book_title}}
Section: {{position}}
Section title: {{section_title}}
Section length: {{word_count}} words

Beginning of the section:
---
{{excerpt}}
---

Is this section front or back matter? Reply with JSON: `is_matter` (boolean) and `label` (1 to 3 words naming what the section is, e.g. "copyright page", empty if is_matter is false).
