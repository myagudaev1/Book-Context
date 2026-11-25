Decision questions for the book profile (engine gemini_hybrid). The shared
input holds the book title and three samples of the text (start, middle, end).
Every question says to judge from the samples only. Language is detected in
code, and `confidence` is the top probability of the `profile` question.

---BLOCK profile---
kind: choice
exhaustive: true
text: >
  Judging only from the three samples of this book, which kind of book is it?
options:
  narrative_fiction: invented characters and events told as one story (a novel or novella)
  memoir: a real person's life told as a story (memoir, autobiography, biography)
  expository: teaches, argues or explains (self-help, business, popular science, essays), even if it contains anecdotes
  collection: several self-contained stories or essays, each with its own characters or topic
  play: drama written as speaker-labelled dialogue with stage directions

---BLOCK pov---
kind: choice
exhaustive: true
text: >
  Judging only from the three samples of this book, from which point of view
  is the book narrated?
options:
  first_person: the narrator says "I" and takes part in or witnesses the events
  second_person: the narration addresses "you" as the protagonist
  third_person: a narrator outside the story tells it with "he", "she" or "they"
  mixed: clearly alternates between different narrators or points of view
  none: there is no narrator, for example a play made of dialogue and stage directions

---BLOCK genre---
kind: choice
catch_all: other
text: >
  Judging only from the three samples of this book, which genre describes the
  book best?
options:
  literary fiction: ""
  historical fiction: ""
  gothic horror: ""
  horror: ""
  psychological fiction: ""
  detective fiction: ""
  crime thriller: ""
  suspense thriller: ""
  spy fiction: ""
  science fiction: ""
  dystopian fiction: ""
  fantasy: ""
  magical realism: ""
  adventure: ""
  romance: ""
  coming-of-age fiction: ""
  children's fiction: ""
  young adult fiction: ""
  war fiction: ""
  western: ""
  satire and humor: ""
  fairy tales and folklore: ""
  short stories: ""
  drama (play): ""
  poetry: ""
  memoir: ""
  biography: ""
  personal finance: ""
  business and management: ""
  self-help: ""
  psychology: ""
  philosophy: ""
  popular science: ""
  history: ""
  politics and society: ""
  religion and spirituality: ""
  health and wellness: ""
  travel writing: ""
  true crime: ""
  investigative journalism: ""
  essays: ""
  other: none of the listed genres fits
