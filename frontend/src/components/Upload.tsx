import { useRef, useState } from "react";
import { PROFILES } from "../labels";
import type { BookListItem } from "../types";
import { EmptyState, ErrorState, Skeleton } from "./ui";

interface DropZoneProps {
  onFile: (file: File) => void;
  busy: boolean;
  compact?: boolean;
}

/** Drop zone for a TXT or EPUB file; the compact form lives in the header. */
export function DropZone({ onFile, busy, compact = false }: DropZoneProps) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);

  const take = (files: FileList | null) => {
    if (files && files[0] && !busy) onFile(files[0]);
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        take(e.dataTransfer.files);
      }}
      className={`rounded-xl border border-dashed transition-colors ${
        over ? "border-ink bg-wash" : "border-ink2/40 bg-card"
      } ${compact ? "" : "px-8 py-10 text-center"}`}
    >
      <input
        ref={input}
        type="file"
        accept=".txt,.epub"
        className="sr-only"
        tabIndex={-1}
        aria-hidden
        onChange={(e) => {
          take(e.target.files);
          e.target.value = "";
        }}
      />
      {compact ? (
        <button
          type="button"
          disabled={busy}
          onClick={() => input.current?.click()}
          className="flex items-center gap-2 rounded-xl px-3 py-1.5 text-[13px] font-medium text-ink2 hover:text-ink"
        >
          {busy ? <span className="spinner" /> : <UploadIcon />}
          {busy ? "Uploading…" : over ? "Drop to analyse" : "Drop a book or browse"}
        </button>
      ) : (
        <>
          <p className="font-serif text-xl text-ink">{over ? "Drop the book to analyse it" : "Drop a book here"}</p>
          <p className="mt-1 text-sm text-muted">TXT or DRM-free EPUB. A novel takes a few minutes to analyse.</p>
          <button
            type="button"
            disabled={busy}
            onClick={() => input.current?.click()}
            className="mt-4 inline-flex items-center gap-2 rounded-lg border border-ink bg-ink px-4 py-2 text-sm font-medium text-white hover:bg-ink2 disabled:opacity-60"
          >
            {busy ? <span className="spinner" /> : <UploadIcon />}
            {busy ? "Uploading…" : "Choose a file"}
          </button>
        </>
      )}
    </div>
  );
}

function UploadIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M8 11V2.5M4.5 5.5 8 2l3.5 3.5M2.5 10.5v2a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1v-2" />
    </svg>
  );
}

interface PickerProps {
  books: BookListItem[] | null;
  error: string | null;
  currentId: string | null;
  onOpen: (id: string) => void;
  onRetry: () => void;
}

/** Header picker: a plain select of the analysed books. */
export function BookSelect({ books, currentId, onOpen }: Omit<PickerProps, "error" | "onRetry">) {
  if (!books || books.length === 0) return null;
  return (
    <label className="flex items-center gap-2 text-[13px] text-muted">
      <span className="sr-only">Open an analysed book</span>
      <select
        value={currentId ?? ""}
        onChange={(e) => e.target.value && onOpen(e.target.value)}
        className="max-w-[220px] truncate rounded-lg border border-line bg-card px-2.5 py-1.5 text-[13px] font-medium text-ink hover:border-ink2/50"
      >
        <option value="" disabled>
          Open an analysed book…
        </option>
        {books.map((b) => (
          <option key={b.book_id} value={b.book_id}>
            {b.title}
          </option>
        ))}
      </select>
    </label>
  );
}

/** Start screen: the analysed books as cards. */
export function BookShelf({ books, error, onOpen, onRetry }: Omit<PickerProps, "currentId">) {
  if (error) {
    return (
      <ErrorState
        title="The book list could not be loaded"
        message={error}
        action={
          <button type="button" onClick={onRetry} className="text-[13px] font-medium text-ink underline underline-offset-2">
            Try again
          </button>
        }
      />
    );
  }
  if (!books) {
    return (
      <div className="grid grid-cols-2 gap-3">
        <Skeleton className="h-[74px]" />
        <Skeleton className="h-[74px]" />
      </div>
    );
  }
  if (books.length === 0) {
    return <EmptyState title="No analysed books yet">Upload one above; it will appear here next time.</EmptyState>;
  }
  return (
    <ul className="grid grid-cols-2 gap-3">
      {books.map((b) => (
        <li key={b.book_id}>
          <button
            type="button"
            onClick={() => onOpen(b.book_id)}
            className="block w-full rounded-xl border border-line bg-card px-4 py-3 text-left transition-colors hover:border-ink2/50 hover:bg-wash"
          >
            <span className="block truncate font-serif text-[17px] text-ink">{b.title}</span>
            <span className="mt-0.5 block truncate text-xs text-muted">
              {[b.author, PROFILES[b.profile].name, `${b.word_count.toLocaleString("en-US")} words`, `${b.segments} contexts`]
                .filter(Boolean)
                .join(" · ")}
            </span>
          </button>
        </li>
      ))}
    </ul>
  );
}
