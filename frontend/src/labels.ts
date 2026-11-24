// Profile-dependent UI labels and plain-language wording for the scores.
// The UI never shows pipeline vocabulary (context, segment, storyline, valence...).

import type { ProfileName, Segment, Stage } from "./types";

export interface ProfileLabels {
  /** Name in the book-type menu. */
  name: string;
  example: string;
  people: string;
  /** "scene" for stories, "section" for non-fiction. */
  scene: string;
  scenes: string;
  /** "thread" for stories, "theme" for non-fiction. */
  thread: string;
  threads: string;
}

const STORY = { scene: "scene", scenes: "scenes", thread: "thread", threads: "threads" };

export const PROFILES: Record<ProfileName, ProfileLabels> = {
  narrative_fiction: { name: "Fiction", example: "a novel or a story", people: "Characters", ...STORY },
  memoir: { name: "Memoir", example: "a life story or biography", people: "People", ...STORY },
  expository: { name: "Non-fiction", example: "self-help, business, ideas", people: "People", scene: "section", scenes: "sections", thread: "theme", threads: "themes" },
  collection: { name: "Short stories", example: "a collection of stories", people: "Characters", ...STORY },
  play: { name: "Play", example: "a script for the stage", people: "Characters", ...STORY },
};

export const PROFILE_ORDER: ProfileName[] = ["narrative_fiction", "memoir", "expository", "collection", "play"];

/** What kind of book this is, in one word for the header ("Novel", "Short story"...). */
export function bookKind(profile: ProfileName, wordCount: number): string {
  if (profile === "narrative_fiction") return wordCount < 20000 ? "Short story" : "Novel";
  return PROFILES[profile].name;
}

export const STAGES: { stage: Stage; label: string }[] = [
  { stage: "ingesting", label: "Reading the book" },
  { stage: "profiling", label: "Working out the book type" },
  { stage: "extracting", label: "Finding the scenes" },
  { stage: "merging", label: "Matching the characters" },
  { stage: "storylines", label: "Grouping into threads" },
  { stage: "trailer", label: "Writing the trailer" },
];

export function capitalize(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function count(n: number, one: string, many: string): string {
  return `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;
}

/** Emotional intensity 1 to 10 in words. */
export function intensityWord(intensity: number): string {
  if (intensity <= 2) return "calm";
  if (intensity <= 4) return "mild";
  if (intensity <= 6) return "noticeable";
  if (intensity <= 8) return "strong";
  return "very strong";
}

/** Mood (-5 to +5) in words, from dark to bright. */
export function moodWord(valence: number): string {
  if (valence <= -4) return "very dark";
  if (valence <= -2) return "dark";
  if (valence <= 1) return "neutral";
  if (valence <= 3) return "bright";
  return "very bright";
}

export function displayName(name: string): string {
  const clean = name.trim();
  return clean.toLowerCase() === "narrator" ? "Narrator (unnamed)" : clean;
}

/** A name at the start of a line or chip: "the creature" -> "The creature". */
export function listName(name: string): string {
  return capitalize(displayName(name));
}

/** The heading of a "story told by a character" bracket. */
export function frameTitle(frame: Segment, short = false): string {
  let who = displayName(frame.narrator || "a character");
  // Short form for the lanes: "Victor Frankenstein" -> "Victor" ("the creature" stays whole).
  if (short && !/^(the|a|an)\s/i.test(who) && !who.startsWith("Narrator")) who = who.split(/\s+/)[0];
  return frame.kind === "letter" ? `Letter from ${who}` : `Story told by ${who}`;
}

/** "Chapter 5" or "Letter 1" from a chapter title such as "Letter 1: To Mrs. Saville". */
export function shortChapter(title: string, index: number): string {
  if (/^\d+$/.test(title)) return `Chapter ${title}`;
  const head = title.split(":")[0].trim();
  return head.length > 0 && head.length <= 24 ? head : `Chapter ${index}`;
}

/** Book warnings that describe a real issue, reworded for readers. */
export function realIssues(warnings: string[], labels: ProfileLabels): string[] {
  return warnings
    .filter((w) => w.startsWith("check:"))
    .map((w) => capitalize(w.replace(/^check:\s*/, "").replace(/storylines?/g, (m) => (m.endsWith("s") ? labels.threads : labels.thread))));
}

export function percent(position: number): string {
  return `${Math.round(position * 100)}%`;
}

/** Width of the label column shared by the lanes and the mood chart, in px. */
export const GUTTER = 172;
/** Right padding of the plot area shared by the lanes and the mood chart, in px. */
export const PLOT_PAD_RIGHT = 14;
