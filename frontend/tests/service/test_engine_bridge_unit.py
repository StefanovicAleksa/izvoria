# Canvas: desktop_test_engine_bridge_v1
# Path: frontend/tests/service/test_engine_bridge_unit.py

"""
The bridge's job is serialization and interlocking, so these tests drive a real QThread and assert
on what crosses back. They use a plain nested event loop with a hard timeout rather than
pytest-qt, to avoid adding a dependency for four tests -- and to make a never-fired signal fail
instead of hanging forever.
"""

import uuid

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402

from izvoria_desktop.domain.enums import (  # noqa: E402
    ApplianceStatus,
    ChatMode,
    IngestMode,
    ReportMode,
    SearchMode,
)
from izvoria_desktop.service.engine_bridge import EngineBridge  # noqa: E402

pytestmark = pytest.mark.gui

SESSION_ID = uuid.UUID("44444444-4444-4444-4444-444444444444")


def wait_for(signal, timeout_ms=5000):
    """Spins an event loop until `signal` fires. Returns the emitted args, or fails on timeout."""
    loop = QEventLoop()
    captured = {}

    def on_signal(*args):
        captured["args"] = args
        loop.quit()

    signal.connect(on_signal)
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    timer.start(timeout_ms)
    loop.exec()
    signal.disconnect(on_signal)

    if "args" not in captured:
        pytest.fail(f"signal did not fire within {timeout_ms}ms")
    return captured["args"]


@pytest.fixture
def bridge(qt_app, stub_gateway):
    instance = EngineBridge(stub_gateway)
    yield instance
    instance.stop(timeout_ms=5000)


class TestBoot:
    def test_boot_moves_the_status_to_ready(self, bridge):
        assert bridge.status is ApplianceStatus.OFFLINE
        bridge.boot()
        wait_for(bridge.booted)
        assert bridge.status is ApplianceStatus.READY
        assert bridge.is_busy is False

    def test_work_before_boot_is_refused_with_a_message(self, bridge):
        # This rejection is synchronous -- it never reaches the worker -- so the listener has to be
        # attached before the call rather than waited on afterwards.
        refusals = []
        bridge.failed.connect(lambda rid, msg: refusals.append((rid, msg)))

        assert bridge.run_search("q", SearchMode.STANDARD) is None

        assert len(refusals) == 1
        request_id, message = refusals[0]
        assert request_id == 0
        assert "not running" in message


class TestSerialization:
    def test_a_second_request_while_busy_is_refused_not_queued(self, bridge):
        # Queueing a second GPU call would collide over a single-slot VRAM pool, and the user
        # would see it fail minutes later for no visible reason.
        bridge.boot()
        wait_for(bridge.booted)

        first = bridge.send_chat("one", SESSION_ID, ChatMode.SINGLE_PASS, 5)
        assert first is not None
        assert bridge.is_busy is True

        second = bridge.send_chat("two", SESSION_ID, ChatMode.SINGLE_PASS, 5)
        assert second is None

        wait_for(bridge.chatFinished)
        assert bridge.is_busy is False

    def test_busy_toggles_around_a_request(self, bridge):
        bridge.boot()
        wait_for(bridge.booted)

        states = []
        bridge.busyChanged.connect(states.append)
        bridge.run_search("q", SearchMode.STANDARD, 5)
        wait_for(bridge.searchFinished)

        assert states == [True, False]

    def test_a_reply_carries_the_request_id_that_asked(self, bridge):
        bridge.boot()
        wait_for(bridge.booted)

        request_id = bridge.run_search("q", SearchMode.STANDARD, 5)
        replied_id, outcome = wait_for(bridge.searchFinished)

        assert replied_id == request_id
        assert outcome.query == "q"


class TestStatus:
    def test_ingestion_reports_the_ingesting_status(self, bridge):
        bridge.boot()
        wait_for(bridge.booted)

        seen = []
        bridge.statusChanged.connect(lambda snapshot: seen.append(snapshot.status))
        bridge.start_ingest("/tmp/media", IngestMode.AUDIO, "en")
        assert bridge.is_ingesting is True

        wait_for(bridge.ingestFinished, timeout_ms=15000)
        assert ApplianceStatus.INGESTING in seen
        assert bridge.is_ingesting is False

    def test_progress_ticks_reach_the_gui_thread(self, bridge):
        bridge.boot()
        wait_for(bridge.booted)

        ticks = []
        bridge.progressTicked.connect(ticks.append)
        bridge.start_ingest("/tmp/media", IngestMode.AUDIO, "en")
        wait_for(bridge.ingestFinished, timeout_ms=15000)

        assert ticks, "the JobManager progress callback produced no ticks"
        assert all(tick.phase for tick in ticks)


class TestFailure:
    def test_a_failing_call_reports_a_user_message_and_clears_busy(self, bridge):
        bridge.boot()
        wait_for(bridge.booted)

        # The stub raises on a prompt containing "fail".
        bridge.send_chat("please fail", SESSION_ID, ChatMode.SINGLE_PASS, 5)
        _request_id, message = wait_for(bridge.failed)

        assert message
        assert bridge.is_busy is False
        assert bridge.status is ApplianceStatus.READY


class TestShutdown:
    def test_stop_joins_the_worker_thread(self, qt_app, stub_gateway):
        instance = EngineBridge(stub_gateway)
        instance.boot()
        wait_for(instance.booted)

        assert instance.stop(timeout_ms=5000) is True
        assert instance._thread.isRunning() is False
        assert instance.status is ApplianceStatus.OFFLINE

    def test_stop_is_idempotent(self, qt_app, stub_gateway):
        instance = EngineBridge(stub_gateway)
        assert instance.stop(timeout_ms=5000) is True
        assert instance.stop(timeout_ms=5000) is True


class TestStopAppliance:
    """Stopping from the UI frees the engine but keeps the worker, so the same window can start it again."""

    def test_it_is_refused_before_boot(self, bridge):
        assert bridge.can_stop is False
        assert bridge.stop_appliance() is None
        assert bridge.status is ApplianceStatus.OFFLINE

    def test_it_is_refused_while_a_job_is_in_flight(self, bridge):
        bridge.boot()
        wait_for(bridge.booted)

        bridge.send_chat("one", SESSION_ID, ChatMode.SINGLE_PASS, 5)
        assert bridge.can_stop is False
        assert bridge.stop_appliance() is None

        wait_for(bridge.chatFinished)
        assert bridge.can_stop is True

    def test_it_shuts_the_engine_down_and_goes_offline(self, bridge, stub_gateway):
        bridge.boot()
        wait_for(bridge.booted)
        states = []
        bridge.busyChanged.connect(states.append)

        assert bridge.stop_appliance() is not None
        wait_for(bridge.stopped)

        assert stub_gateway._booted is False
        assert bridge.status is ApplianceStatus.OFFLINE
        assert bridge.is_busy is False
        assert states == [True, False]
        assert bridge._thread.isRunning() is True
        assert bridge.history_available is False

    def test_the_appliance_boots_again_after_a_stop(self, bridge, stub_gateway):
        bridge.boot()
        wait_for(bridge.booted)
        bridge.stop_appliance()
        wait_for(bridge.stopped)

        bridge.boot()
        wait_for(bridge.booted)

        assert stub_gateway._booted is True
        assert bridge.status is ApplianceStatus.READY

    def test_history_is_closed_while_stopping(self, bridge):
        bridge.boot()
        wait_for(bridge.booted)

        bridge.stop_appliance()
        assert bridge.list_conversations() is None
        wait_for(bridge.stopped)

    def test_a_failed_boot_can_be_retried(self, bridge, stub_gateway, monkeypatch):
        real_boot = stub_gateway.boot
        monkeypatch.setattr(stub_gateway, "boot", lambda: (_ for _ in ()).throw(RuntimeError("db down")))
        bridge.boot()
        wait_for(bridge.failed)
        assert bridge.status is ApplianceStatus.ERROR

        monkeypatch.setattr(stub_gateway, "boot", real_boot)
        bridge.boot()
        wait_for(bridge.booted)
        assert bridge.status is ApplianceStatus.READY


class TestReportRequests:
    def test_planning_and_running_go_through_the_worker_queue(self, bridge):
        bridge._status = ApplianceStatus.READY

        assert bridge.plan_report("a topic", ReportMode.DEEP) is not None
        bridge._pending.clear()
        assert bridge.run_report(object(), ReportMode.EXHAUSTIVE) is not None

    def test_a_running_report_marks_the_bridge_as_researching(self, bridge):
        bridge._status = ApplianceStatus.READY

        bridge.run_report(object(), ReportMode.DEEP)

        assert bridge.is_researching is True
        assert bridge.is_ingesting is False

    def test_cancel_calls_the_gateway_directly_not_through_the_worker(self, bridge, stub_gateway):
        """
        The one deliberate exception to "everything through the worker".

        The worker thread is busy running the very report being cancelled, so a queued call would not
        be delivered until that run had already finished -- which is exactly when it is useless. Safe
        only because the engine just sets a threading.Event here.
        """
        bridge._status = ApplianceStatus.READY
        report_id = uuid.uuid4()
        bridge.run_report(object(), ReportMode.DEEP)

        calls = []
        stub_gateway.request_report_cancel = lambda rid: calls.append(rid) or True

        assert bridge.request_report_cancel(report_id) is True
        # Delivered immediately, while the run is still pending -- not queued behind it.
        assert calls == [report_id]
        assert bridge.is_researching is True

    def test_a_second_request_while_researching_is_refused_not_queued(self, bridge):
        bridge._status = ApplianceStatus.READY
        bridge.run_report(object(), ReportMode.DEEP)

        assert bridge.send_chat("hello", uuid.uuid4(), ChatMode.SINGLE_PASS) is None


class TestLiveCancel:
    """
    Cancel for a mistyped question, search or outline. Like a report's Stop it reaches the gateway directly from
    the GUI thread, because the worker is busy with the call being stopped; the request then ends with
    `cancelled`, never `failed`, so the view can hand the text back instead of showing an error.
    """

    @pytest.fixture
    def slow_bridge(self, bridge, stub_gateway):
        bridge.boot()
        wait_for(bridge.booted)
        stub_gateway._latency = 30.0   # long enough that only a cancel can end the call within the test
        return bridge

    @pytest.mark.parametrize("start", [
        lambda b: b.send_chat("mistyped", SESSION_ID, ChatMode.SINGLE_PASS, 5),
        lambda b: b.run_search("mistyped", SearchMode.STANDARD, 5),
        lambda b: b.plan_report("mistyped", ReportMode.DEEP),
    ], ids=["chat", "search", "report outline"])
    def test_a_live_request_ends_cancelled_not_failed(self, slow_bridge, start):
        failures = []
        slow_bridge.failed.connect(lambda *args: failures.append(args))
        request_id = start(slow_bridge)
        assert slow_bridge.live_request() == request_id

        assert slow_bridge.request_live_cancel() is True
        (cancelled_id,) = wait_for(slow_bridge.cancelled)

        assert cancelled_id == request_id
        assert failures == []
        assert slow_bridge.is_busy is False
        assert slow_bridge.status is ApplianceStatus.READY

    def test_the_cancel_reaches_the_gateway_while_the_call_is_still_pending(self, bridge, stub_gateway):
        bridge._status = ApplianceStatus.READY
        bridge.run_search("q", SearchMode.STANDARD, 5)
        calls = []
        stub_gateway.request_live_cancel = lambda: calls.append("cancel") or True

        assert bridge.request_live_cancel() is True
        assert calls == ["cancel"]
        assert bridge.is_busy is True

    def test_nothing_is_cancelled_when_no_live_request_runs(self, bridge, stub_gateway):
        calls = []
        stub_gateway.request_live_cancel = lambda: calls.append("cancel") or True

        assert bridge.request_live_cancel() is False
        assert calls == []

    def test_a_report_run_is_not_a_live_request(self, bridge):
        """A running report has its own Stop, which keeps what it has written; Cancel must not reach it."""
        bridge._status = ApplianceStatus.READY
        bridge.run_report(object(), ReportMode.DEEP)

        assert bridge.live_request() is None
        assert bridge.request_live_cancel() is False

    def test_the_appliance_answers_again_after_a_cancel(self, slow_bridge, stub_gateway):
        slow_bridge.run_search("mistyped", SearchMode.STANDARD, 5)
        slow_bridge.request_live_cancel()
        wait_for(slow_bridge.cancelled)

        stub_gateway._latency = 0.0
        request_id = slow_bridge.run_search("fixed", SearchMode.STANDARD, 5)
        replied_id, outcome = wait_for(slow_bridge.searchFinished)

        assert (replied_id, outcome.query) == (request_id, "fixed")


class TestHistoryReads:
    """
    History runs on its own thread: an ingestion or report holds the worker for hours, and picking up an
    old conversation must not wait behind it.
    """

    @pytest.fixture
    def blocking_gateway(self):
        import threading

        from izvoria_desktop.data.stub_gateway import StubEngineGateway

        class BlockingIngest(StubEngineGateway):
            def __init__(self):
                super().__init__(latency_seconds=0.0)
                self.release = threading.Event()
                self.history_threads = []

            def ingest(self, path, mode, language):
                self.release.wait(10)
                return super().ingest(path, mode, language)

            def list_conversations(self):
                from PySide6.QtCore import QThread
                self.history_threads.append(QThread.currentThread().objectName())
                return super().list_conversations()

        return BlockingIngest()

    def test_history_answers_while_an_ingestion_holds_the_worker(self, qt_app, blocking_gateway):
        bridge = EngineBridge(blocking_gateway)
        try:
            bridge.boot()
            wait_for(bridge.booted)
            assert bridge.start_ingest("/media", IngestMode.VIDEO, "en") is not None

            bridge.list_conversations()
            (conversations,) = wait_for(bridge.conversationsListed)

            assert bridge.is_ingesting
            assert len(conversations) == 1
            assert blocking_gateway.history_threads == ["izvoria-history"]
        finally:
            blocking_gateway.release.set()
            bridge.stop(timeout_ms=10000)

    def test_history_does_not_touch_the_busy_interlock(self, bridge):
        bridge.boot()
        wait_for(bridge.booted)
        seen = []
        bridge.busyChanged.connect(seen.append)

        bridge.list_searches()
        wait_for(bridge.searchesListed)

        assert seen == [] and not bridge.is_busy

    def test_history_is_refused_before_the_engine_has_started(self, bridge):
        assert bridge.history_available is False
        assert bridge.list_reports() is None

    def test_deleting_re_lists(self, bridge):
        bridge.boot()
        wait_for(bridge.booted)
        bridge.list_searches()
        (before,) = wait_for(bridge.searchesListed)

        bridge.delete_search(before[0].record_id)
        (after,) = wait_for(bridge.searchesListed)

        assert len(after) == len(before) - 1

    def test_a_loaded_conversation_carries_its_session_id(self, bridge):
        bridge.boot()
        wait_for(bridge.booted)
        bridge.list_conversations()
        (conversations,) = wait_for(bridge.conversationsListed)

        bridge.load_conversation(conversations[0].session_id)
        session_id, messages = wait_for(bridge.conversationLoaded)

        assert session_id == conversations[0].session_id and messages

    def test_a_failed_read_names_the_call(self, bridge):
        bridge.boot()
        wait_for(bridge.booted)
        bridge.load_search(uuid.uuid4())
        method, message = wait_for(bridge.historyFailed)
        assert method == "load_search" and "no longer" in message

    def test_resume_is_a_gpu_job_on_the_worker(self, bridge):
        bridge.boot()
        wait_for(bridge.booted)
        bridge.list_reports()
        (reports,) = wait_for(bridge.reportsListed)
        stopped = next(r for r in reports if r.resumable)

        assert bridge.resume_report(stopped.report_id) is not None
        assert bridge.is_researching
        _, document = wait_for(bridge.reportFinished)
        assert document.status is not None and not bridge.is_busy


class TestHistoryReader:
    def test_it_refuses_anything_that_is_not_a_history_call(self, stub_gateway):
        from izvoria_desktop.service.history_reader import HistoryReader
        with pytest.raises(ValueError):
            HistoryReader(stub_gateway).run(1, "ingest", ("/media", IngestMode.VIDEO))


class TestLanguage:
    def test_languages_and_the_active_one_are_known_before_boot(self, bridge):
        assert [option.code for option in bridge.languages] == ["en", "sr"]
        assert bridge.active_language == "en"
        assert bridge.language_name("sr") == "Srpski"

    def test_switching_runs_on_the_worker_and_announces_the_new_language(self, bridge, stub_gateway):
        bridge.boot()
        wait_for(bridge.booted)
        changes = []
        bridge.languageChanged.connect(changes.append)

        assert bridge.switch_language("sr") is not None
        (_rid, code) = wait_for(bridge.languageSwitchFinished)

        assert code == "sr" and changes == ["sr"]
        assert bridge.active_language == stub_gateway.active_language() == "sr"
        assert bridge.is_busy is False

    def test_switching_to_the_active_language_is_not_a_request(self, bridge):
        bridge.boot()
        wait_for(bridge.booted)

        assert bridge.switch_language("en") is None
        assert bridge.is_busy is False

    def test_switching_is_refused_before_boot_and_while_busy(self, bridge):
        assert bridge.switch_language("sr") is None

        bridge.boot()
        wait_for(bridge.booted)
        bridge.start_ingest("/tmp/media", IngestMode.AUDIO, "en")
        assert bridge.switch_language("sr") is None
        wait_for(bridge.ingestFinished, timeout_ms=15000)

    def test_history_is_closed_while_the_engine_is_rebuilt(self, bridge):
        bridge.boot()
        wait_for(bridge.booted)

        bridge.switch_language("sr")
        assert bridge.history_available is False
        wait_for(bridge.languageSwitchFinished)
        assert bridge.history_available is True

    def test_a_batch_in_another_language_switches_the_appliance_to_it(self, bridge, stub_gateway):
        bridge.boot()
        wait_for(bridge.booted)
        changes = []
        bridge.languageChanged.connect(changes.append)

        bridge.start_ingest("/tmp/media", IngestMode.AUDIO, "sr")
        wait_for(bridge.ingestFinished, timeout_ms=15000)

        assert stub_gateway.ingested_languages == ["sr"]
        assert changes == ["sr"] and bridge.active_language == "sr"


class TestYouTubeLinks:
    @pytest.fixture
    def links(self):
        from izvoria_desktop.data.stub_gateway import StubYouTubeLinks

        return StubYouTubeLinks(latency_seconds=0.0)

    @pytest.fixture
    def link_bridge(self, qt_app, stub_gateway, links):
        instance = EngineBridge(stub_gateway, links=links)
        yield instance
        instance.stop(timeout_ms=5000)

    def test_without_yt_dlp_nothing_is_offered(self, bridge):
        assert bridge.links_available is False
        assert bridge.check_links(["https://youtu.be/aaaaaaaaaaa"]) is False

    def test_links_are_checked_before_the_appliance_has_started(self, link_bridge):
        assert link_bridge.check_links(["https://www.youtube.com/playlist?list=PLx"])

        (check,) = wait_for(link_bridge.linksChecked)

        assert len(check.videos) == 3

    def test_the_videos_are_downloaded_then_ingested_as_one_ingest_job(self, link_bridge, stub_gateway, links):
        link_bridge.boot()
        wait_for(link_bridge.booted)
        from izvoria_desktop.domain.entities import YouTubeVideo
        videos = [YouTubeVideo("aaaaaaaaaaa", "Lecture 1")]
        phases = []
        link_bridge.progressTicked.connect(lambda tick: phases.append(tick.phase))

        assert link_bridge.start_link_ingest(videos, "sr") is not None
        assert link_bridge.is_ingesting is True
        # One job at a time: a second batch waits in the queue behind the first
        second = link_bridge.start_ingest("/tmp/media", IngestMode.AUDIO, "en")
        assert [b.position for b in link_bridge.queued_batches if b.batch_id == second] == [1]

        (_rid, summary) = wait_for(link_bridge.ingestFinished, timeout_ms=15000)

        assert links.downloaded == [videos]
        assert stub_gateway.ingested_languages[0] == "sr"
        assert summary.target_path == "/tmp/izvoria-stub-youtube"
        assert phases[0] == "youtube_download" and "file_ingest" in phases


class TestLinkIngestSummary:
    def test_videos_that_could_not_be_downloaded_are_counted_with_the_failures(self, stub_gateway):
        from izvoria_desktop.domain.entities import LinkDownload, YouTubeVideo
        from izvoria_desktop.service.engine_worker import EngineWorker

        class OneFails:
            def download(self, videos, on_tick):
                return LinkDownload("/tmp/yt", downloaded=1,
                                    errors=(("Lecture 2 [b].mp4", "could not be downloaded: Private video"),))

        worker = EngineWorker(stub_gateway, OneFails())
        stub_gateway.boot()
        results = []
        worker.ingestReady.connect(lambda rid, summary: results.append(summary))

        worker.run_ingest_links(7, [YouTubeVideo("a", "Lecture 1")], "en")

        [summary] = results
        assert (summary.scanned, summary.failed) == (4, 2)   # the stub's 3 files, 1 failed, + the download
        assert ("Lecture 2 [b].mp4", "could not be downloaded: Private video") in summary.errors


class TestIngestQueueThroughTheBridge:
    def _spec(self, target, mode=IngestMode.VIDEO):
        from izvoria_desktop.domain.entities import IngestBatchSpec
        return IngestBatchSpec(targets=(target,), mode=mode, language="en", label=target)

    def test_queued_batches_run_in_order_one_after_another(self, bridge, stub_gateway):
        bridge.boot()
        wait_for(bridge.booted)
        finished = []
        bridge.batchFinished.connect(finished.append)

        bridge.enqueue_ingest(self._spec("/a"))
        bridge.enqueue_ingest(self._spec("/b", IngestMode.DOCUMENT))
        wait_for(bridge.batchFinished, timeout_ms=10000)
        if len(finished) < 2:
            wait_for(bridge.batchFinished, timeout_ms=10000)

        assert [b.spec.targets[0] for b in finished] == ["/a", "/b"]
        assert [s.targets[0] for s in stub_gateway.ingested_batches] == ["/a", "/b"]
        assert not bridge.has_queued_work

    def test_a_batch_is_refused_while_the_appliance_is_down(self, bridge):
        assert bridge.enqueue_ingest(self._spec("/a")) is None

    def test_a_waiting_batch_can_be_cancelled_before_it_starts(self, bridge, stub_gateway):
        bridge.boot()
        wait_for(bridge.booted)
        bridge.enqueue_ingest(self._spec("/a"))
        waiting = bridge.enqueue_ingest(self._spec("/b"))

        assert bridge.cancel_batch(waiting)
        wait_for(bridge.batchFinished, timeout_ms=10000)

        assert [s.targets[0] for s in stub_gateway.ingested_batches] == ["/a"]

    def test_stop_reaches_the_gateway_directly_and_the_batch_reports_stopped(self, qt_app):
        from izvoria_desktop.data.stub_gateway import StubEngineGateway
        from izvoria_desktop.domain.enums import BatchStatus
        slow = StubEngineGateway(latency_seconds=0.2)
        bridge = EngineBridge(slow)
        try:
            bridge.boot()
            wait_for(bridge.booted)
            started = []
            bridge.batchStarted.connect(started.append)
            batch_id = bridge.enqueue_ingest(self._spec("/a"))
            if not started:
                wait_for(bridge.batchStarted)
            assert bridge.stop_batch(batch_id)

            (batch,) = wait_for(bridge.batchFinished, timeout_ms=10000)

            assert batch.status is BatchStatus.STOPPED
            assert batch.summary.stopped and batch.summary.removed == 3
        finally:
            bridge.stop(timeout_ms=5000)


class TestLibraryAndReportsThroughTheBridge:
    def test_the_library_is_listed_from_the_reader(self, bridge):
        bridge.boot()
        wait_for(bridge.booted)
        bridge.list_library()
        (items,) = wait_for(bridge.libraryListed)
        assert len(items) == 3

    def test_a_title_and_topic_are_saved_through_the_worker(self, bridge, stub_gateway):
        bridge.boot()
        wait_for(bridge.booted)
        source = stub_gateway.list_library()[0]

        bridge.edit_source_profile(source.source_id, "New title", "New topic")
        (_rid, saved) = wait_for(bridge.profileSaved)

        assert (saved.title, saved.topic) == ("New title", "New topic")

    def test_a_file_is_deleted_through_the_worker(self, bridge, stub_gateway):
        bridge.boot()
        wait_for(bridge.booted)
        source = stub_gateway.list_library()[0]

        bridge.delete_source(source.source_id)
        (_rid, deleted) = wait_for(bridge.sourceDeleted)

        assert deleted == source.source_id
        assert source.source_id not in [s.source_id for s in stub_gateway.list_library()]

    def test_a_report_is_renamed_and_exported(self, bridge, stub_gateway):
        bridge.boot()
        wait_for(bridge.booted)
        report_id = stub_gateway.list_reports()[0].report_id

        bridge.rename_report(report_id, "  Quarterly   review ")
        (ref,) = wait_for(bridge.reportRenamed)
        assert ref.title == "Quarterly review"

        bridge.export_report_pdf(report_id, "/tmp/x.pdf")
        (destination, data) = wait_for(bridge.reportPdfReady)
        assert destination == "/tmp/x.pdf" and data.startswith(b"%PDF")
