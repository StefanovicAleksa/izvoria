# Path: frontend/tests/service/test_ingest_queue_unit.py

"""The desktop's ingestion wait list: order, positions, cancel/stop/dismiss, and hiding a retried failure."""

from izvoria_desktop.domain.entities import IngestBatchSpec, IngestionSummary
from izvoria_desktop.domain.enums import BatchStatus, IngestMode
from izvoria_desktop.service.ingest_queue import IngestQueue


def spec(mode=IngestMode.VIDEO, target="/m"):
    return IngestBatchSpec(targets=(target,), mode=mode, language="en")


class TestOrder:
    def test_batches_run_one_at_a_time_oldest_first(self):
        queue = IngestQueue()
        first, second = queue.enqueue(spec(target="/a")), queue.enqueue(spec(target="/b"))

        running = queue.next_to_run()
        assert running.batch_id == first and running.status is BatchStatus.RUNNING
        assert queue.next_to_run() is None                      # one at a time
        assert [b.position for b in queue.visible()] == [0, 1]  # the second is next in line

        queue.finish(first, IngestionSummary(target_path="/a"))
        assert queue.next_to_run().batch_id == second

    def test_every_change_is_announced_with_the_visible_list(self):
        seen = []
        queue = IngestQueue(on_change=seen.append)
        queue.enqueue(spec())
        assert len(seen) == 1 and seen[0][0].position == 1

    def test_has_work_while_something_runs_or_waits(self):
        queue = IngestQueue()
        assert not queue.has_work
        batch_id = queue.enqueue(spec())
        assert queue.has_work
        queue.next_to_run()
        queue.fail(batch_id, "boom")
        assert not queue.has_work


class TestControls:
    def test_only_a_waiting_batch_can_be_cancelled(self):
        queue = IngestQueue()
        running, waiting = queue.enqueue(spec()), queue.enqueue(spec(IngestMode.DOCUMENT))
        queue.next_to_run()
        assert not queue.cancel(running)
        assert queue.cancel(waiting)
        assert queue.get(waiting).status is BatchStatus.CANCELLED

    def test_only_the_running_batch_can_be_stopped_and_a_stop_reports_as_stopped(self):
        queue = IngestQueue()
        batch_id = queue.enqueue(spec())
        assert not queue.request_stop(batch_id)    # still waiting
        queue.next_to_run()
        assert queue.request_stop(batch_id)
        assert queue.running().status is BatchStatus.STOPPING

        queue.finish(batch_id, IngestionSummary(target_path="/m", stopped=True, removed=3))
        assert queue.get(batch_id).status is BatchStatus.STOPPED

    def test_only_a_finished_batch_can_be_cleared(self):
        queue = IngestQueue()
        batch_id = queue.enqueue(spec())
        assert not queue.dismiss(batch_id)
        queue.next_to_run()
        queue.finish(batch_id, IngestionSummary(target_path="/m"))
        assert queue.dismiss(batch_id)
        assert queue.visible() == []


class TestRetriedFailures:
    def test_a_failed_batch_is_hidden_once_a_newer_batch_of_its_kind_is_queued(self):
        queue = IngestQueue()
        failed = queue.enqueue(spec())
        queue.next_to_run()
        queue.fail(failed, "boom")
        other_kind = queue.enqueue(spec(IngestMode.IMAGE))
        assert failed in [b.batch_id for b in queue.visible()]   # an Images batch is no retry

        queue.enqueue(spec())
        assert failed not in [b.batch_id for b in queue.visible()]
        assert other_kind in [b.batch_id for b in queue.visible()]
