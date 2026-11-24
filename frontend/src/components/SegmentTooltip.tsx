import { EMOTION_COLOR, emotionLabel } from "../emotions";
import { frameTitle, intensityWord, moodWord } from "../labels";
import type { Segment } from "../types";

export interface Hover {
  id: string;
  rect: DOMRect;
}

/** One floating tooltip shared by the lanes and the mood chart. */
export function SegmentTooltip({ segment, rect }: { segment: Segment; rect: DOMRect }) {
  const below = rect.top < 130;
  const x = Math.max(150, Math.min(window.innerWidth - 150, rect.left + rect.width / 2));
  const feeling = segment.reader_feeling.primary;
  const level = segment.emotional_level;
  return (
    <div
      role="tooltip"
      className="pointer-events-none fixed z-50 w-[272px] rounded-lg bg-ink px-3 py-2.5 text-white shadow-lg"
      style={{
        left: x,
        top: below ? rect.bottom + 8 : rect.top - 8,
        transform: below ? "translate(-50%, 0)" : "translate(-50%, -100%)",
      }}
    >
      {segment.synthetic ? (
        <>
          <p className="text-[13px] font-semibold leading-snug">{frameTitle(segment)}</p>
          <p className="mt-1 text-xs text-white/70">Click to see what happens in it</p>
        </>
      ) : (
        <>
          <p className="text-[13px] font-semibold leading-snug">{segment.title}</p>
          <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
            <dt className="text-white/60">Reader feels</dt>
            <dd className="flex items-center gap-1.5">
              <span className="inline-block h-2.5 w-2.5 rounded-full ring-1 ring-white/70" style={{ background: EMOTION_COLOR[feeling] }} />
              {emotionLabel(feeling)}
            </dd>
            <dt className="text-white/60">Emotional intensity</dt>
            <dd>
              {intensityWord(level.intensity)} <span className="tabular-nums text-white/50">({level.intensity}/10)</span>
            </dd>
            <dt className="text-white/60">Mood</dt>
            <dd>{moodWord(level.valence)}</dd>
          </dl>
        </>
      )}
    </div>
  );
}
