import { EMOTIONS, EMOTION_COLOR, emotionLabel, intensityOpacity } from "../emotions";

/** The 12 emotion colours and the other visual encodings of the lanes and the arc. */
export function Legend({ hasNested, hasFrames }: { hasNested: boolean; hasFrames: boolean }) {
  const sample = EMOTION_COLOR.sadness;
  return (
    <div className="border-t border-line px-5 py-3.5 text-xs text-ink2">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <span className="font-medium text-ink">Colour: what the reader feels</span>
        <ul className="flex flex-wrap gap-x-3.5 gap-y-1.5">
          {EMOTIONS.map((e) => (
            <li key={e} className="flex items-center gap-1.5">
              <span aria-hidden className="h-2.5 w-2.5 rounded-[3px]" style={{ background: EMOTION_COLOR[e] }} />
              {emotionLabel(e)}
            </li>
          ))}
        </ul>
      </div>
      <div className="mt-2.5 flex flex-wrap items-center gap-x-6 gap-y-2 text-muted">
        <span className="flex items-center gap-1.5">
          Intensity 1
          <span aria-hidden className="flex gap-px">
            {[1, 4, 7, 10].map((i) => (
              <span key={i} className="h-2.5 w-4 rounded-[2px]" style={{ background: sample, opacity: intensityOpacity(i) }} />
            ))}
          </span>
          10 (stronger colour, bigger dot)
        </span>
        {hasNested && (
          <span className="flex items-center gap-1.5">
            <span
              aria-hidden
              className="h-2.5 w-5 rounded-[2px]"
              style={{ backgroundImage: `repeating-linear-gradient(135deg, ${sample} 0 2px, transparent 2px 4px)`, boxShadow: `inset 0 0 0 1px ${sample}` }}
            />
            Nested context (flashback, dream, letter) above its parent
          </span>
        )}
        {hasFrames && (
          <span className="flex items-center gap-1.5">
            <span aria-hidden className="mt-1 h-[6px] w-5 rounded-t-[3px] border-x border-t border-ink2/70" />
            Story told by a character
          </span>
        )}
      </div>
    </div>
  );
}
