import { useCallback, useEffect, useRef, useState } from "react";
import type { ProgressEvent } from "./types";
import { cancelRun, runToCompletion } from "./client";

/**
 * A live run (chat, search, outline) that its user can cancel: the Cancel button and Esc of the views that start one.
 *
 * A Cancel pressed before the API has even returned the run's id is remembered and sent the moment it does, so
 * an early click is never lost. Cancelling stops the run at its next step; the promise `start` returned then
 * rejects with an error isCancelled() recognises.
 */
export function useLiveRun() {
  const runId = useRef<string | null>(null);
  const wanted = useRef(false);
  const [running, setRunning] = useState(false);
  const [cancelling, setCancelling] = useState(false);

  const start = useCallback(<T,>(url: string, body: unknown, onProgress?: (e: ProgressEvent) => void): Promise<T> => {
    runId.current = null;
    wanted.current = false;
    setCancelling(false);
    setRunning(true);
    return runToCompletion<T>(url, body, onProgress, (id) => {
      runId.current = id;
      if (wanted.current) cancelRun(id).catch(() => {});
    }).finally(() => {
      runId.current = null;
      setRunning(false);
      setCancelling(false);
    });
  }, []);

  const cancel = useCallback(() => {
    if (wanted.current) return;
    wanted.current = true;
    setCancelling(true);
    if (runId.current) cancelRun(runId.current).catch(() => {});
  }, []);

  // Esc cancels, as in the desktop app, wherever focus is
  useEffect(() => {
    if (!running) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") cancel();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [running, cancel]);

  return { start, cancel, cancelling };
}
