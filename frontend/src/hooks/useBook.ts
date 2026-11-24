// All server state: the cached-book list, the current book, its analysis job.

import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, errorMessage } from "../api";
import type { Book, BookListItem, JobStatus, ProfileName } from "../types";

export type Phase = "idle" | "loading" | "running" | "ready" | "error";

const MAX_POLL_FAILURES = 5;

/** Network failures and 5xx answers are worth retrying; 4xx answers are not. */
function isTransient(err: unknown): boolean {
  return err instanceof ApiError && (err.code === "network" || err.status >= 500);
}

function idFromHash(): string | null {
  const match = /book=([0-9a-f]{64})/.exec(window.location.hash);
  return match ? match[1] : null;
}

export function useBook() {
  const [books, setBooks] = useState<BookListItem[] | null>(null);
  const [booksError, setBooksError] = useState<string | null>(null);
  const [bookId, setBookId] = useState<string | null>(null);
  const [book, setBook] = useState<Book | null>(null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [job, setJob] = useState<JobStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [trailerBusy, setTrailerBusy] = useState(false);
  const [trailerError, setTrailerError] = useState<string | null>(null);
  const run = useRef(0); // bumping it cancels any polling loop still in flight

  const refreshBooks = useCallback(async () => {
    try {
      setBooks(await api.listBooks());
      setBooksError(null);
    } catch (err) {
      setBooksError(errorMessage(err));
    }
  }, []);

  /** Follow a book until it is ready: poll its job if one is running, then load it. */
  const follow = useCallback(
    async (id: string) => {
      const token = ++run.current;
      const alive = () => run.current === token;
      setBookId(id);
      setBook(null);
      setError(null);
      setJob(null);
      setTrailerError(null);
      setPhase("loading");
      window.history.replaceState(null, "", `#book=${id}`);
      try {
        let failures = 0;
        for (;;) {
          let status: JobStatus;
          try {
            status = await api.status(id);
            failures = 0;
          } catch (err) {
            // A long analysis must survive a brief network or server hiccup:
            // keep polling unless it fails several times in a row.
            if (!isTransient(err) || ++failures >= MAX_POLL_FAILURES) throw err;
            await new Promise((resolve) => setTimeout(resolve, 2000));
            if (!alive()) return;
            continue;
          }
          if (!alive()) return;
          if (status.stage === "done") break;
          if (status.stage === "error") {
            setError(status.message);
            setPhase("error");
            return;
          }
          setJob(status);
          setPhase("running");
          await new Promise((resolve) => setTimeout(resolve, 1000));
          if (!alive()) return;
        }
        const loaded = await api.book(id);
        if (!alive()) return;
        setBook(loaded);
        setPhase("ready");
        void refreshBooks();
      } catch (err) {
        if (!alive()) return;
        setError(errorMessage(err));
        setPhase("error");
      }
    },
    [refreshBooks],
  );

  const upload = useCallback(
    async (file: File) => {
      setUploading(true);
      setUploadError(null);
      try {
        const reply = await api.upload(file);
        void follow(reply.book_id);
      } catch (err) {
        setUploadError(errorMessage(err));
      } finally {
        setUploading(false);
      }
    },
    [follow],
  );

  const overrideProfile = useCallback(
    async (profile: ProfileName) => {
      if (!bookId) return;
      try {
        await api.setProfile(bookId, profile);
        void follow(bookId);
      } catch (err) {
        setUploadError(errorMessage(err));
      }
    },
    [bookId, follow],
  );

  const regenerateTrailer = useCallback(async () => {
    if (!bookId) return;
    setTrailerBusy(true);
    setTrailerError(null);
    try {
      const reply = await api.regenerateTrailer(bookId);
      setBook((current) => (current ? { ...current, trailer: reply.trailer, warnings: reply.warnings } : current));
    } catch (err) {
      setTrailerError(errorMessage(err));
    } finally {
      setTrailerBusy(false);
    }
  }, [bookId]);

  const close = useCallback(() => {
    run.current++;
    setBookId(null);
    setBook(null);
    setPhase("idle");
    setError(null);
    window.history.replaceState(null, "", window.location.pathname);
    void refreshBooks();
  }, [refreshBooks]);

  useEffect(() => {
    void refreshBooks();
    const initial = idFromHash();
    if (initial) void follow(initial);
    return () => {
      run.current++;
    };
  }, [refreshBooks, follow]);

  return {
    books, booksError, refreshBooks,
    bookId, book, phase, job, error,
    open: follow, close,
    upload, uploading, uploadError, clearUploadError: () => setUploadError(null),
    overrideProfile,
    regenerateTrailer, trailerBusy, trailerError,
  };
}
