import { useEffect, useRef, useState } from "react";
import { PROFILES, PROFILE_ORDER } from "../labels";
import type { Book, ProfileName } from "../types";
import { buttonClass, primaryButtonClass } from "./ui";

interface Props {
  profile: Book["profile"];
  onOverride: (profile: ProfileName) => void;
}

/** Detected profile and genre. Click to pick another profile; confirming re-runs the analysis. */
export function ProfileBadge({ profile, onOverride }: Props) {
  const [open, setOpen] = useState(false);
  const [pending, setPending] = useState<ProfileName | null>(null);
  const root = useRef<HTMLDivElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  usePopoverDismiss(root, open, () => setOpen(false));

  useEffect(() => {
    if (pending) dialog.current?.showModal();
    else dialog.current?.close();
  }, [pending]);

  return (
    <div ref={root} className="relative">
      <button
        type="button"
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        title="Change the book type"
        className="inline-flex items-center gap-1.5 rounded-full border border-line bg-card py-1 pr-2 pl-2.5 text-xs text-ink2 hover:border-ink2/50"
      >
        <span className="font-semibold text-ink">{PROFILES[profile.profile].name}</span>
        <span aria-hidden>·</span>
        <span className="max-w-[160px] truncate">{profile.genre}</span>
        {profile.overridden && <span className="text-muted">(set by you)</span>}
        <Chevron />
      </button>

      {open && (
        <div role="menu" className="absolute left-0 top-full z-30 mt-1.5 w-72 rounded-xl border border-line bg-card p-1.5 shadow-lg">
          <p className="px-2.5 pt-1.5 pb-2 text-xs leading-relaxed text-muted">
            {profile.overridden ? "Book type set by you." : `Detected automatically (${Math.round(profile.confidence * 100)}% sure).`}{" "}
            The type changes how the book is read and the labels on this page.
          </p>
          {PROFILE_ORDER.map((name) => {
            const current = name === profile.profile;
            return (
              <button
                key={name}
                type="button"
                role="menuitemradio"
                aria-checked={current}
                disabled={current}
                onClick={() => {
                  setOpen(false);
                  setPending(name);
                }}
                className={`flex w-full items-baseline gap-2 rounded-lg px-2.5 py-1.5 text-left text-[13px] ${
                  current ? "bg-wash" : "hover:bg-wash"
                }`}
              >
                <span className="w-3 text-ink">{current ? "✓" : ""}</span>
                <span className="font-medium text-ink">{PROFILES[name].name}</span>
                <span className="truncate text-xs text-muted">{PROFILES[name].example}</span>
              </button>
            );
          })}
        </div>
      )}

      <dialog
        ref={dialog}
        onClose={() => setPending(null)}
        className="m-auto w-[420px] rounded-xl border border-line bg-card p-0 text-ink shadow-xl"
      >
        {pending && (
          <div className="p-6">
            <h2 className="font-serif text-xl">Re-run the analysis as {PROFILES[pending].name}?</h2>
            <p className="mt-2 text-sm leading-relaxed text-ink2">
              The whole book is analysed again with the new type. This takes a few minutes, and the current contexts,{" "}
              {PROFILES[profile.profile].storylines.toLowerCase()} and trailer are replaced.
            </p>
            <div className="mt-5 flex justify-end gap-2">
              <button type="button" autoFocus className={buttonClass} onClick={() => setPending(null)}>
                Cancel
              </button>
              <button
                type="button"
                className={primaryButtonClass}
                onClick={() => {
                  const chosen = pending;
                  setPending(null);
                  onOverride(chosen);
                }}
              >
                Re-run analysis
              </button>
            </div>
          </div>
        )}
      </dialog>
    </div>
  );
}

function Chevron() {
  return (
    <svg width="10" height="10" viewBox="0 0 10 10" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden>
      <path d="M2 3.5 5 6.5 8 3.5" />
    </svg>
  );
}

/** Close a popover on outside click or Escape. */
export function usePopoverDismiss(root: React.RefObject<HTMLElement | null>, open: boolean, close: () => void) {
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (root.current && !root.current.contains(e.target as Node)) close();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [root, open, close]);
}

/** Small header indicator that lists book.warnings on click. */
export function WarningsIndicator({ warnings }: { warnings: string[] }) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  usePopoverDismiss(root, open, () => setOpen(false));
  if (warnings.length === 0) return null;
  const label = `${warnings.length} analysis ${warnings.length === 1 ? "note" : "notes"}`;
  return (
    <div ref={root} className="relative">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        className="inline-flex items-center gap-1.5 rounded-full border border-line bg-card px-2.5 py-1 text-xs text-muted hover:border-ink2/50 hover:text-ink2"
      >
        <svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden>
          <circle cx="8" cy="8" r="6.2" />
          <path d="M8 7.2v3.6M8 5v.2" />
        </svg>
        {label}
      </button>
      {open && (
        <div className="absolute left-0 top-full z-30 mt-1.5 w-80 rounded-xl border border-line bg-card p-3.5 shadow-lg">
          <p className="text-xs leading-relaxed text-muted">
            Small repairs and checks from the analysis. The book is still usable.
          </p>
          <ul className="mt-2 max-h-60 space-y-1.5 overflow-y-auto text-[13px] leading-snug text-ink2">
            {warnings.map((w, i) => (
              <li key={i} className="flex gap-2">
                <span aria-hidden className="text-muted">–</span>
                <span>{w}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
