// The single emotion colour map (CLAUDE.md 2.5). Every component imports from here.
//
// Twelve hues cannot all be told apart by colour alone (checked with a palette
// validator: several pairs are close for colour-blind readers), so the UI never
// relies on colour only: the emotion name is always written next to the colour
// in tooltips, chips and the legend.

import type { Emotion } from "./types";

export const EMOTIONS: Emotion[] = [
  "joy", "trust", "inspiration", "amusement", "anticipation", "curiosity",
  "surprise", "suspense", "fear", "sadness", "anger", "disgust",
];

export const EMOTION_COLOR: Record<Emotion, string> = {
  joy: "#dba300",
  trust: "#2f9e44",
  inspiration: "#0e8f7e",
  amusement: "#9fbf2f",
  anticipation: "#ef7fb0",
  curiosity: "#22b0d6",
  surprise: "#5a45c8",
  suspense: "#ee7a26",
  fear: "#a03cc0",
  sadness: "#3b82e0",
  anger: "#d42f3f",
  disgust: "#84801a",
};

export function emotionLabel(emotion: Emotion): string {
  return emotion.charAt(0).toUpperCase() + emotion.slice(1);
}

/** Block opacity from intensity: 0.35 at 1, 1.0 at 10. */
export function intensityOpacity(intensity: number): number {
  const clamped = Math.max(1, Math.min(10, intensity));
  return 0.35 + ((clamped - 1) / 9) * 0.65;
}

/** The emotion colour as rgba with the given alpha (for tints and highlights). */
export function emotionTint(emotion: Emotion, alpha: number): string {
  const hex = EMOTION_COLOR[emotion];
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
}
