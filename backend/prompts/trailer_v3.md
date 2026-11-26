You write the script for a 30-second trailer of a book. You get the book's title, author, profile and genre, its main characters, its storylines, and a small set of segments chosen for the trailer, each with a role (what it is for in the trailer), its text (up to 300 words, cut at a sentence end), its emotional scores and a short verbatim quote. You get no other text of the book.

Use only what is given. Describe visuals from the segment texts given here, never from a film or TV adaptation: no actors, no famous film imagery, no costumes or settings the texts do not support. If a detail is not given, keep the visual simple rather than inventing a famous look.

## The script

- 6 to 10 shots. Shots are in order and cover exactly 0 to 30 seconds with no gaps and no overlaps: the first starts at 0, each next shot starts where the previous one ends, the last ends at 30. Use decimal seconds (e.g. 4.5).
- Voiceover: 70 to 80 words in total across all shots — count them before you answer. Some shots may have no voiceover (empty string), for example the fast montage or the title card. Short, spoken sentences; no spoilers of the ending.
- Each shot has:
  - `visual`: what we see, concrete and filmable, one or two sentences.
  - `voiceover`: the spoken line for this shot, or "".
  - `music_sfx`: music and sound for this shot, a few words.
  - `on_screen_text`: text shown on screen, or "" (the title card shows the book title and author).
  - `source_segment_id`: the id of the given segment this shot draws on, or null for shots that come from no single segment (the title card). Never cite an id that is not in the list.
  - `video_prompt`: a self-contained prompt for a text-to-video model: subject, setting, action, camera, light, mood, style, in one paragraph. No real actors' names, no film titles.
- `logline`: one sentence that sells the book without spoiling it.
---BLOCK fiction---
Structure (fiction, memoir, play):
- 0 to 5 s — hook: an arresting image or line from the opening (the `establishing` segment) that raises a question.
- 5 to 20 s — build: the `rising` segments, tension climbing shot by shot, introducing the main characters.
- 20 to 27 s — fast montage at the peak: quick cuts from the `peak` segments, little or no voiceover.
- 27 to 30 s — title card.
---BLOCK expository---
Structure (expository non-fiction):
- 0 to 5 s — a provocative question that the `hook` anecdote makes urgent.
- 5 to 15 s — the story: the `hook` anecdote, shown.
- 15 to 25 s — key ideas: the `central idea` and the `key lesson` segments, one clear claim per shot.
- 25 to 30 s — the promise of the book, and the title card.
---USER---
Book: {{book}}
Profile: {{profile}} (genre: {{genre}})

Main characters:
{{characters}}

Storylines:
{{storylines}}

{{structure}}

Segments chosen for the trailer, in the order to use them, one JSON object per line:
{{segments}}

Reply with JSON: {"logline": "...", "shots": [{"timecode_start", "timecode_end", "visual", "voiceover", "music_sfx", "on_screen_text", "source_segment_id", "video_prompt"}]}.
