import { useEffect, useRef, useState } from "react";
import { bookKind, count, PROFILES, PROFILE_ORDER } from "../labels";
import type { Book, ProfileName } from "../types";
import { buttonClass, primaryButtonClass } from "./ui";

interface Props {
  profile: Book["profile"];
  wordCount: number;
  sceneCount: number;
  onOverride: (profile: ProfileName) => void;
}

/** Header line "Novel · gothic fiction · 115 scenes" with an edit icon that opens the book-type menu.
 * Confirming another type re-runs the analysis. */
export function ProfileBadge({ profile, wordCount, sceneCount, onOverride }: Props) {
  const [open, setOpen] = useState(false);
  const [pending, setPending] = useState<ProfileName | null>(null);
  const root = useRef<HTMLDivElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  usePopoverDismiss(root, open, () => setOpen(false));
  const labels = PROFILES[profile.profile];

  useEffect(() => {
    if (pending) dialog.current?.showModal();
    else dialog.current?.close();
  }, [pending]);

  return (
    <div ref={root} className="relative flex min-w-0 items-center gap-1.5">
      <p className="truncate text-[13px] text-ink2">
        {[bookKind(profile.profile, wordCount), profile.genre, count(sceneCount, labels.scene, labels.scenes)].filter(Boolean).join(" · ")}
      </p>
      <button
        type="button"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label="Change the book type"
        onClick={() => setOpen((v) => !v)}
        title="Change the book type"
        className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-muted hover:bg-wash hover:text-ink"
      >
        <PencilIcon />
      </button>

      {open && (
        <div role="menu" className="absolute left-0 top-full z-30 mt-1.5 w-72 rounded-xl border border-line bg-card p-1.5 shadow-lg">
          <p className="px-2.5 pt-1.5 pb-2 text-xs leading-relaxed text-muted">
            {profile.overridden ? "You set this book type." : "The app guessed this book type."} If it is wrong, pick another and the book
            is read again.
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
            <h2 className="font-serif text-xl">Read the book again as {PROFILES[pending].name.toLowerCase()}?</h2>
            <p className="mt-2 text-sm leading-relaxed text-ink2">
              The whole book is read again as {PROFILES[pending].name.toLowerCase()}. This takes a few minutes, and the current{" "}
              {labels.scenes}, {labels.threads} and trailer are replaced.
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
                Read it again
              </button>
            </div>
          </div>
        )}
      </dialog>
    </div>
  );
}

function PencilIcon() {
  return (
    <svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M11 2.5 13.5 5 5.5 13H3v-2.5z" />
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
