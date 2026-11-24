// Profile-dependent UI labels (CLAUDE.md 2.6) and small text helpers.

import type { ProfileName, Stage } from "./types";

export interface ProfileLabels {
  name: string;
  example: string;
  people: string;
  storylines: string;
  storyline: string;
}

export const PROFILES: Record<ProfileName, ProfileLabels> = {
  narrative_fiction: { name: "Fiction", example: "a novel or a story", people: "Characters", storylines: "Storylines", storyline: "Storyline" },
  memoir: { name: "Memoir", example: "a life story or biography", people: "People", storylines: "Life threads", storyline: "Life thread" },
  expository: { name: "Expository", example: "self-help, business, ideas", people: "People", storylines: "Themes", storyline: "Theme" },
  collection: { name: "Collection", example: "short stories", people: "Characters", storylines: "Stories", storyline: "Story" },
  play: { name: "Play", example: "a script for the stage", people: "Characters", storylines: "Storylines", storyline: "Storyline" },
};

export const PROFILE_ORDER: ProfileName[] = ["narrative_fiction", "memoir", "expository", "collection", "play"];

export const STAGES: { stage: Stage; label: string }[] = [
  { stage: "ingesting", label: "Reading the book" },
  { stage: "profiling", label: "Detecting the book type" },
  { stage: "extracting", label: "Finding contexts" },
  { stage: "merging", label: "Merging characters" },
  { stage: "storylines", label: "Grouping storylines" },
  { stage: "trailer", label: "Writing the trailer" },
];

export function words(text: string): string {
  return text.replace(/_/g, " ");
}

export function signed(value: number): string {
  return value > 0 ? `+${value}` : value < 0 ? `−${Math.abs(value)}` : "0";
}

export function percent(position: number): string {
  return `${Math.round(position * 100)}%`;
}

export function displayName(name: string): string {
  return name.trim().toLowerCase() === "narrator" ? "Narrator (unnamed)" : name;
}

/** Width of the label column shared by the lanes and the arc chart, in px. */
export const GUTTER = 172;
/** Right padding of the plot area shared by the lanes and the arc chart, in px. */
export const PLOT_PAD_RIGHT = 14;
