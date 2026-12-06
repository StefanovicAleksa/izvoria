# Path: frontend/izvoria_desktop/service/ingest_queue.py

"""
The desktop's ingestion wait list: batches queued one after another, run one at a time.

The web version keeps its queue on the server because it runs for many users; the desktop runs for one person, so
the queue lives in memory for as long as the window is open. What it copies from the web is what the user sees:
a position in line, Cancel for a batch that hasn't started, Stop for the running one, a ✕ to clear a finished one,
and a failed or cancelled batch hidden once a newer batch of the same kind is under way (it was retried).

Qt-free, so the rules are tested as plain Python; EngineBridge owns one and runs what `next_to_run` hands it.
"""

import itertools
from dataclasses import replace
from typing import Callable, Dict, List, Optional

from izvoria_desktop.domain.entities import IngestBatchSpec, IngestionSummary, QueuedBatch
from izvoria_desktop.domain.enums import BatchStatus

_FAILED_KINDS = (BatchStatus.FAILED, BatchStatus.CANCELLED)


class IngestQueue:
    def __init__(self, on_change: Optional[Callable[[List[QueuedBatch]], None]] = None):
        self._ids = itertools.count(1)
        self._batches: Dict[int, QueuedBatch] = {}
        self._on_change = on_change

    # ---------- adding ----------

    def enqueue(self, spec: IngestBatchSpec) -> int:
        batch_id = next(self._ids)
        self._batches[batch_id] = QueuedBatch(batch_id=batch_id, spec=spec)
        self._changed()
        return batch_id

    # ---------- what runs ----------

    def next_to_run(self) -> Optional[QueuedBatch]:
        """The oldest waiting batch, marked RUNNING; None while one runs or nothing waits."""
        if self.running() is not None:
            return None
        waiting = self._waiting()
        if not waiting:
            return None
        batch = replace(waiting[0], status=BatchStatus.RUNNING, position=0)
        self._batches[batch.batch_id] = batch
        self._changed()
        return batch

    def running(self) -> Optional[QueuedBatch]:
        return next((b for b in self._batches.values() if b.status in (BatchStatus.RUNNING, BatchStatus.STOPPING)),
                    None)

    def get(self, batch_id: int) -> Optional[QueuedBatch]:
        return self._batches.get(batch_id)

    @property
    def has_work(self) -> bool:
        """A batch runs or waits."""
        return self.running() is not None or bool(self._waiting())

    # ---------- the user's controls ----------

    def cancel(self, batch_id: int) -> bool:
        """Takes a waiting batch out of line. A running one is stopped with request_stop instead."""
        batch = self._batches.get(batch_id)
        if batch is None or batch.status is not BatchStatus.WAITING:
            return False
        self._batches[batch_id] = replace(batch, status=BatchStatus.CANCELLED, position=0)
        self._changed()
        return True

    def request_stop(self, batch_id: int) -> bool:
        batch = self._batches.get(batch_id)
        if batch is None or batch.status is not BatchStatus.RUNNING:
            return False
        self._batches[batch_id] = replace(batch, status=BatchStatus.STOPPING)
        self._changed()
        return True

    def dismiss(self, batch_id: int) -> bool:
        """Clears a finished batch from the list."""
        batch = self._batches.get(batch_id)
        if batch is None or not batch.status.is_finished:
            return False
        del self._batches[batch_id]
        self._changed()
        return True

    # ---------- outcomes ----------

    def finish(self, batch_id: int, summary: IngestionSummary) -> None:
        status = BatchStatus.STOPPED if summary.stopped else BatchStatus.DONE
        self._settle(batch_id, status, summary=summary)

    def fail(self, batch_id: int, message: str) -> None:
        self._settle(batch_id, BatchStatus.FAILED, error=message)

    def _settle(self, batch_id: int, status: BatchStatus, summary: Optional[IngestionSummary] = None,
                error: str = "") -> None:
        batch = self._batches.get(batch_id)
        if batch is None:
            return
        self._batches[batch_id] = replace(batch, status=status, position=0, summary=summary, error=error)
        self._changed()

    # ---------- what the list shows ----------

    def visible(self) -> List[QueuedBatch]:
        """
        Every batch in queue order, positions filled in, without a failed or cancelled batch that a newer batch of
        the same kind (waiting, running or done) has replaced -- the web's rule for a retried batch.
        """
        ordered = sorted(self._batches.values(), key=lambda b: b.batch_id)
        positions = {b.batch_id: index for index, b in enumerate(self._waiting(), start=1)}
        shown: List[QueuedBatch] = []
        for batch in ordered:
            if batch.status in _FAILED_KINDS and any(
                    other.batch_id > batch.batch_id and other.spec.mode is batch.spec.mode
                    and other.status not in _FAILED_KINDS for other in ordered):
                continue
            shown.append(replace(batch, position=positions.get(batch.batch_id, 0)))
        return shown

    def _waiting(self) -> List[QueuedBatch]:
        return sorted((b for b in self._batches.values() if b.status is BatchStatus.WAITING),
                      key=lambda b: b.batch_id)

    def _changed(self) -> None:
        if self._on_change is not None:
            self._on_change(self.visible())
