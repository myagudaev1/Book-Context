// Small shared pieces: emotion chip, section card, empty / loading / error blocks.

import type { ReactNode } from "react";
import { EMOTION_COLOR, emotionLabel } from "../emotions";
import type { Emotion } from "../types";

export function EmotionDot({ emotion, size = 10 }: { emotion: Emotion; size?: number }) {
  return (
    <span
      aria-hidden
      className="inline-block shrink-0 rounded-full"
      style={{ width: size, height: size, background: EMOTION_COLOR[emotion] }}
    />
  );
}

/** Colour dot plus the emotion's name: colour is never the only cue. */
export function EmotionChip({ emotion, strong = false }: { emotion: Emotion; strong?: boolean }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border border-line bg-card px-2 py-0.5 text-ink ${
        strong ? "text-sm font-semibold" : "text-xs font-medium"
      }`}
    >
      <EmotionDot emotion={emotion} size={strong ? 11 : 9} />
      {emotionLabel(emotion)}
    </span>
  );
}

export function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <section className={`rounded-xl border border-line bg-card ${className}`}>{children}</section>;
}

export function CardHeader({ title, hint, action }: { title: string; hint?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-4 px-5 pt-4 pb-3">
      <div className="min-w-0">
        <h2 className="text-[15px] font-semibold tracking-tight text-ink">{title}</h2>
        {hint && <p className="mt-0.5 text-xs leading-relaxed text-muted">{hint}</p>}
      </div>
      {action}
    </div>
  );
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="px-5 py-8 text-center">
      <p className="text-sm font-medium text-ink2">{title}</p>
      {children && <div className="mt-1 text-xs leading-relaxed text-muted">{children}</div>}
    </div>
  );
}

export function ErrorState({ title, message, action }: { title: string; message: string; action?: ReactNode }) {
  return (
    <div role="alert" className="rounded-lg border border-alert/30 bg-alert/5 px-4 py-3 text-sm">
      <p className="font-semibold text-alert">{title}</p>
      <p className="mt-0.5 leading-relaxed text-ink2">{message}</p>
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}

export function Skeleton({ className = "" }: { className?: string }) {
  return <div aria-hidden className={`skeleton ${className}`} />;
}

export const buttonClass =
  "inline-flex items-center gap-2 rounded-lg border border-line bg-card px-3 py-1.5 text-[13px] font-medium text-ink transition-colors hover:border-ink2/50 hover:bg-wash disabled:opacity-60 disabled:hover:bg-card";

export const primaryButtonClass =
  "inline-flex items-center gap-2 rounded-lg border border-ink bg-ink px-3 py-1.5 text-[13px] font-medium text-white transition-colors hover:bg-ink2 disabled:opacity-60";

export function Label({ children }: { children: ReactNode }) {
  return <h3 className="text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">{children}</h3>;
}
