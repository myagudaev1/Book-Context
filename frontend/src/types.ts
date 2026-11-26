// Mirrors backend/schemas.py (book.json and the API replies).

export type Emotion =
  | "joy" | "trust" | "fear" | "surprise" | "sadness" | "disgust"
  | "anger" | "anticipation" | "suspense" | "curiosity" | "inspiration" | "amusement";

export type ProfileName = "narrative_fiction" | "memoir" | "expository" | "collection" | "play";
export type Presence = "on_scene" | "mentioned" | "remote";

export interface Chapter {
  index: number;
  title: string | null;
  first_sentence_id: string;
}

export interface SegmentCharacter {
  id: string;
  name: string;
  presence: Presence;
  role: "main" | "supporting";
  emotion: Emotion | null;
}

export interface Segment {
  id: string;
  start: string;
  end: string;
  position_start: number;
  position_end: number;
  parent_id: string | null;
  narrative_mode: "scene" | "summary" | "description" | "reflection";
  kind: string;
  time_frame: "present" | "past" | "future" | "imagined";
  narrator: string;
  synthetic: boolean;
  location: string | null;
  title: string;
  summary: string;
  characters: SegmentCharacter[];
  emotional_level: { intensity: number; valence: number; dominant_emotion: Emotion };
  reader_feeling: { primary: Emotion; secondary: Emotion | null; why: string };
  evidence_quote: string;
  quote_found: boolean;
  confidence: number;
  storyline_id: string | null;
  secondary_storyline_id: string | null;
  /** Words lazy: title is an evidence snippet and summary and "why" are placeholders until fetched. */
  words_pending?: boolean;
}

export interface SegmentWords {
  segment_id: string;
  title: string;
  summary: string;
  why: string;
}

export interface Character {
  id: string;
  name: string;
  aliases: string[];
  type: string;
  description: string;
  segment_count: number;
}

export interface Storyline {
  id: string;
  name: string;
  description: string;
  segment_ids: string[];
}

export interface ArcPoint {
  segment_id: string;
  position: number;
  intensity: number;
  valence: number;
}

export interface Shot {
  timecode_start: number;
  timecode_end: number;
  visual: string;
  voiceover: string;
  music_sfx: string;
  on_screen_text: string;
  source_segment_id: string | null;
  video_prompt: string;
}

export interface Trailer {
  logline: string;
  shots: Shot[];
  warnings: string[];
}

export interface Book {
  meta: { title: string; author: string | null; language: string; word_count: number; chapters: Chapter[] };
  profile: { profile: ProfileName; genre: string; pov: string; confidence: number; overridden: boolean };
  characters: Character[];
  segments: Segment[];
  storylines: Storyline[];
  arc: ArcPoint[];
  trailer: Trailer;
  stats: { segments: number; nested_segments: number; failed_chunks: string[]; quote_match_rate: number };
  warnings: string[];
}

export interface BookListItem {
  book_id: string;
  title: string;
  author: string | null;
  profile: ProfileName;
  word_count: number;
  segments: number;
  warnings: number;
}

export type Stage =
  | "queued" | "ingesting" | "profiling" | "extracting" | "merging"
  | "storylines" | "trailer" | "done" | "error";

export interface JobStatus {
  book_id: string;
  stage: Stage;
  progress: number;
  message: string;
}

export interface TextSentence {
  id: string;
  paragraph: string;
  chapter: number | null;
  text: string;
  in_range: boolean;
}
