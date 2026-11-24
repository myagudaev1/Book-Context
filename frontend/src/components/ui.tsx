// Small shared pieces: emotion chip, section card, empty / loading / error blocks.

import { useEffect, useState, type ReactNode } from "react";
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

export function CardHeader({ title, info, hint, action }: { title: string; info?: string; hint?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-4 px-5 pt-4 pb-3">
      <div className="min-w-0">
        <h2 className="flex items-center gap-1.5 text-[15px] font-semibold tracking-tight text-ink">
          {title}
          {info && <InfoTip text={info} />}
        </h2>
        {hint && <p className="mt-0.5 text-[13px] leading-relaxed text-ink2">{hint}</p>}
      </div>
      {action}
    </div>
  );
}

/** A small "i" that explains the area next to it on hover or keyboard focus. */
export function InfoTip({ text, align = "left" }: { text: string; align?: "left" | "right" }) {
  return (
    <span className="group relative inline-flex align-middle">
      <button
        type="button"
        aria-label={text}
        className="flex h-4 w-4 items-center justify-center rounded-full border border-muted/70 text-[10px] font-semibold leading-none text-muted hover:border-ink hover:text-ink"
      >
        i
      </button>
      <span
        role="tooltip"
        className={`pointer-events-none absolute top-full z-40 mt-1.5 hidden w-64 rounded-lg bg-ink px-3 py-2 text-xs font-normal normal-case leading-relaxed tracking-normal text-white shadow-lg group-hover:block group-focus-within:block ${
          align === "right" ? "right-0" : "-left-2"
        }`}
      >
        {text}
      </span>
    </span>
  );
}

/** Two or more options, one active (a segmented control). */
export function Toggle<T extends string>({ options, value, onChange, label }: { options: { value: T; label: string }[]; value: T; onChange: (v: T) => void; label: string }) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex rounded-lg border border-line bg-wash/70 p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          onClick={() => onChange(o.value)}
          className={`rounded-md px-2.5 py-1 text-xs font-medium ${o.value === value ? "bg-card text-ink shadow-sm" : "text-muted hover:text-ink"}`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** Copy text to the clipboard, with a short "Copied" confirmation. */
export function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");
  useEffect(() => {
    if (state === "idle") return;
    const t = window.setTimeout(() => setState("idle"), 1800);
    return () => window.clearTimeout(t);
  }, [state]);
  return (
    <button
      type="button"
      onClick={() =>
        navigator.clipboard.writeText(text).then(
          () => setState("copied"),
          () => setState("failed"),
        )
      }
      className={`${buttonClass} !px-2.5 !py-1 !text-xs`}
    >
      {state === "copied" ? "Copied ✓" : state === "failed" ? "Could not copy" : label}
    </button>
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
