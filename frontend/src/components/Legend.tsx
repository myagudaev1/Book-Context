import { EMOTIONS, EMOTION_COLOR, emotionLabel, intensityOpacity } from "../emotions";
import type { ProfileLabels } from "../labels";
import type { Emotion } from "../types";

interface Props {
  labels: ProfileLabels;
  /** Reader feelings that actually appear in this book: only these are listed. */
  used: Set<Emotion>;
  hasNested: boolean;
  hasFrames: boolean;
}

/** Explains every mark drawn in the lanes, briefly, right under them. */
export function Legend({ labels, used, hasNested, hasFrames }: Props) {
  const sample = EMOTION_COLOR.sadness;
  return (
    <div className="border-t border-line px-5 py-3 text-xs text-ink2">
      <div className="flex flex-wrap items-center gap-x-3.5 gap-y-1.5">
        <span className="font-medium text-ink">Colour = what the reader feels:</span>
        {EMOTIONS.filter((e) => used.has(e)).map((e) => (
          <span key={e} className="flex items-center gap-1.5">
            <span aria-hidden className="h-2.5 w-2.5 rounded-[3px]" style={{ background: EMOTION_COLOR[e] }} />
            {emotionLabel(e)}
          </span>
        ))}
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-6 gap-y-1.5 text-ink2">
        <span className="flex items-center gap-1.5">
          <span aria-hidden className="flex gap-px">
            {[2, 5, 8, 10].map((i) => (
              <span key={i} className="h-2.5 w-3 rounded-[2px]" style={{ background: sample, opacity: intensityOpacity(i) }} />
            ))}
          </span>
          Stronger colour = higher emotional intensity
        </span>
        {hasNested && (
          <span className="flex items-center gap-1.5">
            <span
              aria-hidden
              className="h-2.5 w-5 rounded-[2px]"
              style={{ backgroundImage: `repeating-linear-gradient(135deg, ${sample} 0 2px, transparent 2px 4px)`, boxShadow: `inset 0 0 0 1px ${sample}` }}
            />
            Striped block = a {labels.scene} inside another {labels.scene} (a dream, a letter, a memory)
          </span>
        )}
        {hasFrames && (
          <span className="flex items-center gap-1.5">
            <span aria-hidden className="mt-1 h-[6px] w-5 rounded-t-[3px] border-x border-t border-ink2/70" />
            Bracket = a story told by a character
          </span>
        )}
      </div>
    </div>
  );
}
