# Canvas: desktop_engine_bridge_v1
# Path: frontend/izvoria_desktop/service/engine_bridge.py

"""
The GUI thread's single point of contact with the appliance.

Views never see the worker, the gateway or anything from `app.*`. They call request methods here
and connect to the signals here. Requests cross to the worker thread as queued signal emissions,
which is what makes them serialize: one engine call at a time, matching a VRAM pool that holds
one model at a time.
"""

import itertools
import logging
import uuid
from typing import Dict, FrozenSet, List, Optional

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal

from izvoria_desktop.domain.entities import (
    GlossaryOption, IngestBatchSpec, LanguageOption, QueuedBatch, StatusSnapshot,
)
from izvoria_desktop.domain.enums import ApplianceStatus, BatchStatus, ChatMode, IngestMode, SearchMode
from izvoria_desktop.domain.interfaces import IEngineGateway, IYouTubeLinks
from izvoria_desktop.exceptions.gateway import RequestCancelledError
from izvoria_desktop.service.engine_worker import EngineWorker
from izvoria_desktop.service.history_reader import HistoryReader
from izvoria_desktop.service.ingest_queue import IngestQueue
from izvoria_desktop.service.link_checker import LinkChecker
from izvoria_desktop.utils.i18n import N_, tr

# The requests request_live_cancel can stop: everything that runs as an engine live call
_LIVE_KINDS = ("chat", "search", "report_plan")

logger = logging.getLogger(__name__)


class EngineBridge(QObject):
    """
    Owns the worker thread and tracks what is in flight.

    `busyChanged(True)` is the UI's interlock: while a call is running the composer and the search
    button are disabled, so a double-click cannot enqueue a second GPU call behind the first.
    """

    # Requests, connected to worker slots with a queued connection.
    _bootRequested = Signal()
    _chatRequested = Signal(int, str, object, object, int)
    _searchRequested = Signal(int, str, object, int)
    _ingestRequested = Signal(int, str, object, str)  # rid, path, IngestMode, language
    _linkIngestRequested = Signal(int, object, str)   # rid, List[YouTubeVideo], language
    _linkCheckRequested = Signal(object)              # links -- to the LINK CHECKER thread
    _languageRequested = Signal(int, str)             # rid, language code
    _reportPlanRequested = Signal(int, str, object)   # rid, topic, ReportMode
    _reportRequested = Signal(int, object, object)    # rid, ReportPlanDraft, ReportMode
    _resumeRequested = Signal(int, object)            # rid, report_id
    _hydrateRequested = Signal(int, object)
    _shutdownRequested = Signal()
    _stopRequested = Signal(int)                      # rid -- stops the engine, keeps the worker thread
    _historyRequested = Signal(int, str, object)      # rid, gateway method, args -- to the READER thread
    _ingestBatchRequested = Signal(int, object)       # rid, IngestBatchSpec
    _editProfileRequested = Signal(int, object, str, str)  # rid, source_id, title, topic
    _deleteSourceRequested = Signal(int, object)      # rid, source_id

    # Results, for views to connect to.
    booted = Signal()
    stopped = Signal()                            # the engine was stopped from the UI; it can be booted again
    chatFinished = Signal(int, object)
    searchFinished = Signal(int, object)
    ingestFinished = Signal(int, object)
    evidenceFinished = Signal(int, object)
    reportPlanFinished = Signal(int, object)
    reportFinished = Signal(int, object)
    languageSwitchFinished = Signal(int, object)  # rid, the language code switched to
    languageChanged = Signal(str)                 # the active language, whenever it changes
    progressTicked = Signal(object)
    failed = Signal(int, str)
    cancelled = Signal(int)                       # rid: a chat, search or outline stopped by request_live_cancel
    busyChanged = Signal(bool)
    statusChanged = Signal(object)

    # History results. Never touch busy/status: reading history is not "the appliance working".
    conversationsListed = Signal(object)          # List[ConversationRef]
    conversationLoaded = Signal(object, object)   # session_id, List[ChatMessage]
    searchesListed = Signal(object)               # List[SearchRecordRef]
    searchLoaded = Signal(object)                 # SearchOutcome (saved)
    reportsListed = Signal(object)                # List[ReportRef]
    reportLoaded = Signal(object)                 # ReportDocument
    reportPlanLoaded = Signal(object)             # ReportPlanDraft
    historyFailed = Signal(str, str)              # gateway method, user message
    libraryListed = Signal(object)                # List[LibrarySource]
    reportRenamed = Signal(object)                # ReportRef
    reportPdfReady = Signal(str, object)          # destination path, PDF bytes

    # The ingestion queue
    queueChanged = Signal(object)                 # List[QueuedBatch], as the list shows them
    batchStarted = Signal(object)                 # QueuedBatch now running
    batchFinished = Signal(object)                # QueuedBatch, finished (done, stopped or failed)

    # Library edits (worker thread)
    profileSaved = Signal(int, object)            # rid, LibrarySource
    sourceDeleted = Signal(int, object)           # rid, source_id

    # YouTube link checks (their own thread; no engine involved)
    linksChecked = Signal(object)                 # LinkCheck
    linkCheckFailed = Signal(str)                 # user message

    def __init__(self, gateway: IEngineGateway, parent: Optional[QObject] = None,
                 links: Optional[IYouTubeLinks] = None):
        """`links` is None where yt-dlp isn't installed: the Ingest view then offers no YouTube links."""
        super().__init__(parent)
        self._links = links
        # Kept for ONE purpose: request_report_cancel, which must reach the engine without going
        # through the worker queue it is trying to interrupt. Nothing else here may call it directly.
        self._gateway = gateway
        self._ids = itertools.count(1)
        self._pending: Dict[int, str] = {}
        # A cancel pressed before the engine started the call finds nothing to stop; it is asked again until the
        # engine takes it or the request ends (see request_live_cancel)
        self._cancel_wanted: Optional[int] = None
        self._cancel_retry = QTimer(self)
        self._cancel_retry.setInterval(100)
        self._cancel_retry.timeout.connect(self._retry_live_cancel)
        self._status = ApplianceStatus.OFFLINE
        self._stopped = False
        # Configuration reads, not engine calls: safe on the GUI thread, and needed before boot to fill the
        # language pickers. The worker reports every change after that.
        self._languages = gateway.languages()
        self._active_language = gateway.active_language()

        self._thread = QThread()
        self._thread.setObjectName("izvoria-engine")
        self._worker = EngineWorker(gateway, links)
        self._worker.moveToThread(self._thread)

        # Requests in. Queued because emitter and receiver live on different threads.
        self._bootRequested.connect(self._worker.boot)
        self._chatRequested.connect(self._worker.run_chat)
        self._searchRequested.connect(self._worker.run_search)
        self._ingestRequested.connect(self._worker.run_ingest)
        self._linkIngestRequested.connect(self._worker.run_ingest_links)
        self._languageRequested.connect(self._worker.run_switch_language)
        self._reportPlanRequested.connect(self._worker.run_report_plan)
        self._reportRequested.connect(self._worker.run_report)
        self._hydrateRequested.connect(self._worker.run_hydrate)
        self._shutdownRequested.connect(self._worker.shutdown)
        self._stopRequested.connect(self._worker.stop_engine)
        self._ingestBatchRequested.connect(self._worker.run_ingest_batch)
        self._editProfileRequested.connect(self._worker.run_edit_profile)
        self._deleteSourceRequested.connect(self._worker.run_delete_source)

        # Results out.
        self._worker.booted.connect(self._on_booted)
        self._worker.engineStopped.connect(self._on_engine_stopped)
        self._worker.chatReady.connect(lambda rid, msg: self._settle(rid, self.chatFinished, msg))
        self._worker.searchReady.connect(lambda rid, res: self._settle(rid, self.searchFinished, res))
        self._worker.ingestReady.connect(self._on_ingest_done)
        self._worker.evidenceReady.connect(lambda rid, ev: self._settle(rid, self.evidenceFinished, ev))
        self._worker.reportPlanReady.connect(
            lambda rid, plan: self._settle(rid, self.reportPlanFinished, plan))
        self._worker.reportReady.connect(
            lambda rid, report: self._settle(rid, self.reportFinished, report))
        self._worker.activeLanguage.connect(self._on_active_language)
        self._worker.languageSwitched.connect(self._on_language_switched)
        self._worker.progressed.connect(self.progressTicked)
        self._worker.progressed.connect(self._repeat_stop_if_pending)
        self._worker.failed.connect(self._on_failed)
        # Bound methods, not lambdas: a lambda has no owner, so PySide runs it on the worker thread the moment the
        # worker emits, and a quick result was announced before the GUI thread had connected to it
        self._worker.profileReady.connect(self._on_profile_ready)
        self._worker.sourceDeleted.connect(self._on_source_deleted)

        # DirectConnection, deliberately. `finished` is emitted on the worker thread while stop()
        # is blocked in thread.wait() on the GUI thread. A QThread object's affinity is the GUI
        # thread, so an auto connection would queue quit() behind a GUI event loop that is not
        # running -- a guaranteed deadlock until the timeout. QThread.quit() is documented
        # thread-safe, so invoking it directly on the worker thread is both correct and the only
        # thing that terminates the loop here.
        self._worker.finished.connect(
            self._thread.quit, Qt.ConnectionType.DirectConnection
        )
        self._thread.finished.connect(self._worker.deleteLater)
        self._resumeRequested.connect(self._worker.run_resume_report)

        # The second deliberate exception to "one engine thread", after request_report_cancel: history
        # reads run on their own thread so they stay usable while ingestion or a report holds the worker
        # for hours. Safe because HistoryReader only reaches database-only gateway methods.
        self._history_args: Dict[int, tuple] = {}
        self._pdf_destinations: Dict[int, str] = {}
        # The ingestion queue, and which request runs which batch
        self._queue = IngestQueue(on_change=self.queueChanged.emit)
        self._batch_for_request: Dict[int, int] = {}
        self._reader_thread = QThread()
        self._reader_thread.setObjectName("izvoria-history")
        self._reader = HistoryReader(gateway)
        self._reader.moveToThread(self._reader_thread)
        self._historyRequested.connect(self._reader.run)
        self._reader.ready.connect(self._on_history_ready)
        self._reader.failed.connect(self._on_history_failed)
        self._reader_thread.finished.connect(self._reader.deleteLater)

        # Checking YouTube links is network only, so it gets a thread of its own too (service/link_checker.py)
        self._checker_thread = QThread()
        self._checker_thread.setObjectName("izvoria-links")
        if links is not None:
            self._checker = LinkChecker(links)
            self._checker.moveToThread(self._checker_thread)
            self._linkCheckRequested.connect(self._checker.run)
            self._checker.ready.connect(self.linksChecked)
            self._checker.failed.connect(self.linkCheckFailed)
            self._checker_thread.finished.connect(self._checker.deleteLater)

        self._thread.start()
        self._reader_thread.start()
        if links is not None:
            self._checker_thread.start()

    # ---------- state ----------

    @property
    def status(self) -> ApplianceStatus:
        return self._status

    @property
    def is_busy(self) -> bool:
        return bool(self._pending)

    @property
    def is_ingesting(self) -> bool:
        return "ingest" in self._pending.values()

    @property
    def languages(self) -> List[LanguageOption]:
        return list(self._languages)

    @property
    def active_language(self) -> str:
        return self._active_language

    def language_name(self, code: str) -> str:
        return next((option.name for option in self._languages if option.code == code), code)

    def _set_status(self, status: ApplianceStatus, detail: str = "") -> None:
        """`detail` is an English key (the status bar translates it) or a message already translated."""
        self._status = status
        self.statusChanged.emit(StatusSnapshot(status=status, detail=detail))

    # ---------- requests ----------

    def boot(self) -> None:
        # ERROR too: a failed boot offers "Retry start", which has to reach the worker
        if self._status not in (ApplianceStatus.OFFLINE, ApplianceStatus.ERROR) or self._stopped:
            return
        self._set_status(ApplianceStatus.BOOTING, N_("Loading the appliance…"))
        self._bootRequested.emit()

    @property
    def can_stop(self) -> bool:
        """Only an idle, running appliance can be stopped: never mid-boot and never under a job."""
        return self._status is ApplianceStatus.READY and not self._pending and not self._stopped

    def stop_appliance(self) -> Optional[int]:
        """
        Stops the engine and frees its VRAM without closing the app; `boot()` starts it again. Refused
        (None) while anything is in flight: a job holds the GPU, and the pipelines have no safe stop point.
        """
        if not self.can_stop:
            return None
        request_id = self._begin("stop", ApplianceStatus.WORKING, N_("Stopping the appliance…"))
        if request_id is None:
            return None
        self._stopRequested.emit(request_id)
        return request_id

    def send_chat(
        self,
        prompt: str,
        session_id: uuid.UUID,
        mode: ChatMode,
        limit: int = 5,
    ) -> Optional[int]:
        request_id = self._begin("chat", ApplianceStatus.WORKING, N_("Answering…"))
        if request_id is None:
            return None
        self._chatRequested.emit(request_id, prompt, session_id, mode, limit)
        return request_id

    def run_search(self, prompt: str, mode: SearchMode, limit: int = 5) -> Optional[int]:
        request_id = self._begin("search", ApplianceStatus.WORKING, N_("Searching…"))
        if request_id is None:
            return None
        self._searchRequested.emit(request_id, prompt, mode, limit)
        return request_id

    def start_ingest(self, path: str, mode: IngestMode, language: str) -> Optional[int]:
        """A folder as one batch; queued like any other. Returns the batch id."""
        return self.enqueue_ingest(IngestBatchSpec(targets=(path,), mode=mode, language=language, label=path))

    # ---------- the ingestion queue ----------

    def enqueue_ingest(self, spec: IngestBatchSpec) -> Optional[int]:
        """
        Adds a batch to the queue and starts it at once when the appliance is free. Refused (None) only while the
        appliance is down: a batch queued behind a chat turn or another batch simply waits its turn.
        """
        if self._stopped or self._status in (ApplianceStatus.OFFLINE, ApplianceStatus.BOOTING, ApplianceStatus.ERROR):
            self.failed.emit(0, tr("The appliance is not running yet."))
            return None
        batch_id = self._queue.enqueue(spec)
        self._dispatch_next()
        return batch_id

    def cancel_batch(self, batch_id: int) -> bool:
        """Takes a batch that hasn't started out of the queue."""
        return self._queue.cancel(batch_id)

    def stop_batch(self, batch_id: int) -> bool:
        """
        Stops the running batch at its next checkpoint. Calls the gateway DIRECTLY from the GUI thread, like
        request_report_cancel and for the same reason: the worker is busy running the batch being stopped.
        Safe because the engine only sets a flag.
        """
        running = self._queue.running()
        if running is None or running.batch_id != batch_id or not self._queue.request_stop(batch_id):
            return False
        if not self._gateway.request_ingest_stop():
            logger.info("Stop asked, but no batch was running in the engine yet; it stops at its first checkpoint.")
        return True

    def _repeat_stop_if_pending(self, _tick) -> None:
        """
        A Stop pressed in the moment between dispatching a batch and the engine starting it found nothing to stop.
        Every tick of a batch marked STOPPING asks again, so such a stop lands at the batch's first checkpoint.
        Setting the engine's flag twice is harmless.
        """
        running = self._queue.running()
        if running is not None and running.status is BatchStatus.STOPPING:
            self._gateway.request_ingest_stop()

    def dismiss_batch(self, batch_id: int) -> bool:
        return self._queue.dismiss(batch_id)

    @property
    def queued_batches(self) -> List[QueuedBatch]:
        return self._queue.visible()

    @property
    def has_queued_work(self) -> bool:
        """A batch runs or waits: what closing the window has to ask about."""
        return self._queue.has_work

    def _dispatch_next(self) -> None:
        """Starts the next waiting batch when nothing else holds the appliance."""
        if self._stopped or self._pending or self._status not in (ApplianceStatus.READY,):
            return
        batch = self._queue.next_to_run()
        if batch is None:
            return
        request_id = self._begin("ingest", ApplianceStatus.INGESTING, N_("Adding material…"))
        if request_id is None:
            self._queue.fail(batch.batch_id, tr("The appliance is already working on something."))
            return
        self._batch_for_request[request_id] = batch.batch_id
        self.batchStarted.emit(batch)
        self._ingestBatchRequested.emit(request_id, batch.spec)

    # ---------- glossaries and file kinds (configuration and files only: safe on the GUI thread) ----------

    def accepted_suffixes(self) -> Dict[IngestMode, FrozenSet[str]]:
        return self._gateway.accepted_suffixes()

    def glossary_options(self, language: str) -> List[GlossaryOption]:
        return self._gateway.glossary_options(language)

    def default_glossary(self, language: str) -> Optional[str]:
        return self._gateway.default_glossary(language)

    def remember_glossary(self, language: str, key: Optional[str]) -> None:
        self._gateway.remember_glossary(language, key)

    def import_glossary(self, language: str, path: str) -> GlossaryOption:
        """Raises a DesktopError (InvalidRequestError) naming what is wrong with the file."""
        return self._gateway.import_glossary(language, path)

    # ---------- library ----------

    def list_library(self) -> Optional[int]:
        return self._history("list_library")

    def edit_source_profile(self, source_id: uuid.UUID, title: str, topic: str) -> Optional[int]:
        request_id = self._begin("edit_profile", ApplianceStatus.WORKING, N_("Saving…"))
        if request_id is None:
            return None
        self._editProfileRequested.emit(request_id, source_id, title, topic)
        return request_id

    def delete_source(self, source_id: uuid.UUID) -> Optional[int]:
        request_id = self._begin("delete_source", ApplianceStatus.WORKING, N_("Deleting…"))
        if request_id is None:
            return None
        self._deleteSourceRequested.emit(request_id, source_id)
        return request_id

    # ---------- reports: rename and PDF (reader thread) ----------

    def rename_report(self, report_id: uuid.UUID, title: str) -> Optional[int]:
        return self._history("rename_report", report_id, title)

    def export_report_pdf(self, report_id: uuid.UUID, destination: str) -> Optional[int]:
        request_id = self._history("export_report_pdf", report_id)
        if request_id is not None:
            self._pdf_destinations[request_id] = destination
        return request_id

    @property
    def links_available(self) -> bool:
        return self._links is not None

    def check_links(self, links: List[str]) -> bool:
        """Reads what the links hold on the checker thread; the answer is `linksChecked` or `linkCheckFailed`."""
        if self._links is None or self._stopped:
            return False
        self._linkCheckRequested.emit(list(links))
        return True

    def start_link_ingest(self, videos: list, language: str, glossary_key: Optional[str] = None) -> Optional[int]:
        """Downloads the YouTube videos, then ingests them as a Video batch: one queued batch from start to end."""
        if self._links is None:
            return None
        return self.enqueue_ingest(IngestBatchSpec(targets=(), mode=IngestMode.VIDEO, language=language,
                                                   glossary_key=glossary_key, videos=tuple(videos),
                                                   label=tr("YouTube videos")))

    def switch_language(self, code: str) -> Optional[int]:
        """Rebuilds the engine in `code` on the worker thread. None when refused or already active."""
        if code == self._active_language:
            return None
        request_id = self._begin("language", ApplianceStatus.WORKING, N_("Switching the answer language…"))
        if request_id is None:
            return None
        self._languageRequested.emit(request_id, code)
        return request_id

    def plan_report(self, topic: str, mode) -> Optional[int]:
        request_id = self._begin("report_plan", ApplianceStatus.WORKING, N_("Planning the report…"))
        if request_id is None:
            return None
        self._reportPlanRequested.emit(request_id, topic, mode)
        return request_id

    def run_report(self, plan, mode) -> Optional[int]:
        request_id = self._begin("report", ApplianceStatus.RESEARCHING, N_("Researching…"))
        if request_id is None:
            return None
        self._reportRequested.emit(request_id, plan, mode)
        return request_id

    def resume_report(self, report_id: uuid.UUID) -> Optional[int]:
        request_id = self._begin("report", ApplianceStatus.RESEARCHING, N_("Resuming the report…"))
        if request_id is None:
            return None
        self._resumeRequested.emit(request_id, report_id)
        return request_id

    # ---------- history (reader thread) ----------

    def list_conversations(self) -> Optional[int]:
        return self._history("list_conversations")

    def load_conversation(self, session_id: uuid.UUID) -> Optional[int]:
        return self._history("load_conversation", session_id)

    def delete_conversation(self, session_id: uuid.UUID) -> Optional[int]:
        return self._history("delete_conversation", session_id)

    def list_searches(self) -> Optional[int]:
        return self._history("list_searches")

    def load_search(self, record_id: uuid.UUID) -> Optional[int]:
        return self._history("load_search", record_id)

    def delete_search(self, record_id: uuid.UUID) -> Optional[int]:
        return self._history("delete_search", record_id)

    def list_reports(self) -> Optional[int]:
        return self._history("list_reports")

    def load_report(self, report_id: uuid.UUID) -> Optional[int]:
        return self._history("load_report", report_id)

    def load_report_plan(self, report_id: uuid.UUID) -> Optional[int]:
        return self._history("load_report_plan", report_id)

    @property
    def history_available(self) -> bool:
        """History lives in the appliance database, which only exists once the engine has started."""
        # Not while the engine is rebuilt in another language or stopped: its database pool is being disposed
        return (self._status not in (ApplianceStatus.OFFLINE, ApplianceStatus.BOOTING, ApplianceStatus.ERROR)
                and not {"language", "stop"} & set(self._pending.values()))

    def _history(self, method: str, *args) -> Optional[int]:
        if not self.history_available or self._stopped:
            return None
        request_id = next(self._ids)
        self._history_args[request_id] = args
        self._historyRequested.emit(request_id, method, args)
        return request_id

    def _on_history_ready(self, request_id: int, method: str, payload) -> None:
        args = self._history_args.pop(request_id, ())
        if method == "list_conversations":
            self.conversationsListed.emit(payload)
        elif method == "load_conversation":
            self.conversationLoaded.emit(args[0], payload)
        elif method == "delete_conversation":
            self.list_conversations()
        elif method == "list_searches":
            self.searchesListed.emit(payload)
        elif method == "load_search":
            self.searchLoaded.emit(payload)
        elif method == "delete_search":
            self.list_searches()
        elif method == "list_reports":
            self.reportsListed.emit(payload)
        elif method == "load_report":
            self.reportLoaded.emit(payload)
        elif method == "load_report_plan":
            self.reportPlanLoaded.emit(payload)
        elif method == "list_library":
            self.libraryListed.emit(payload)
        elif method == "rename_report":
            self.reportRenamed.emit(payload)
            self.list_reports()
        elif method == "export_report_pdf":
            destination = self._pdf_destinations.pop(request_id, "")
            self.reportPdfReady.emit(destination, payload)

    def _on_history_failed(self, request_id: int, method: str, message: str) -> None:
        self._history_args.pop(request_id, None)
        self._pdf_destinations.pop(request_id, None)
        self.historyFailed.emit(method, message)

    def request_report_cancel(self, report_id) -> bool:
        """
        Calls the gateway DIRECTLY from the GUI thread, deliberately bypassing the worker queue.

        Everything else in this class is a queued signal so engine calls serialize onto one thread. A
        cancel cannot be: the worker is busy running the very report this is stopping, so a queued call
        would not be delivered until that run finished -- which is precisely when it is useless.

        Safe because `cancel_research_report` only sets a threading.Event. No model, no database, no
        blocking work happens on the GUI thread here.
        """
        return self._gateway.request_report_cancel(report_id)

    def live_request(self) -> Optional[int]:
        """The chat, search or report outline in flight, if any: what request_live_cancel would stop."""
        return next((rid for rid, kind in self._pending.items() if kind in _LIVE_KINDS), None)

    def request_live_cancel(self) -> bool:
        """
        Stops the chat, search or report outline in flight, returning whether there was one. Like
        request_report_cancel, it calls the gateway DIRECTLY from the GUI thread: the worker is busy with the very
        call this stops. The request then ends with `cancelled`, not `failed`, once the engine reaches its next
        step. Pressed in the moment between sending the request and the engine starting it, the engine has
        nothing to stop yet, so it is asked again every 100 ms until it takes the cancel or the request ends.
        """
        request_id = self.live_request()
        if request_id is None:
            return False
        self._cancel_wanted = request_id
        self._set_status(self._status, N_("Cancelling…"))
        if not self._gateway.request_live_cancel():
            self._cancel_retry.start()
        return True

    def _retry_live_cancel(self) -> None:
        if self._cancel_wanted is None or self._cancel_wanted not in self._pending:
            self._cancel_wanted = None
            self._cancel_retry.stop()
        elif self._gateway.request_live_cancel():
            self._cancel_retry.stop()

    @property
    def is_researching(self) -> bool:
        return "report" in self._pending.values()

    def hydrate_evidence(self, chunk_ids: List[uuid.UUID]) -> Optional[int]:
        request_id = self._begin("hydrate", ApplianceStatus.WORKING, N_("Loading excerpts…"))
        if request_id is None:
            return None
        self._hydrateRequested.emit(request_id, list(chunk_ids))
        return request_id

    def _begin(self, kind: str, status: ApplianceStatus, detail: str) -> Optional[int]:
        """
        Refuses a request the appliance cannot take right now, rather than letting it queue up
        behind a long job and surface as a confusing error minutes later.
        """
        if self._status is ApplianceStatus.OFFLINE or self._status is ApplianceStatus.BOOTING:
            self.failed.emit(0, tr("The appliance is not running yet."))
            return None
        if self._pending:
            self.failed.emit(0, tr("The appliance is already working on something."))
            return None

        request_id = next(self._ids)
        self._pending[request_id] = kind
        self.busyChanged.emit(True)
        self._set_status(status, detail)
        return request_id

    # ---------- results ----------

    def _on_language_switched(self, request_id: int, code: str) -> None:
        self._on_active_language(code)
        self._settle(request_id, self.languageSwitchFinished, code)

    def _on_active_language(self, code: str) -> None:
        if code != self._active_language:
            self._active_language = code
            self.languageChanged.emit(code)

    def _on_booted(self) -> None:
        self._set_status(ApplianceStatus.READY, N_("Ready"))
        self.booted.emit()
        self._dispatch_next()

    def _on_engine_stopped(self, request_id: int) -> None:
        # Not _settle: that would report the appliance READY
        self._pending.pop(request_id, None)
        if not self._pending:
            self.busyChanged.emit(False)
        self._set_status(ApplianceStatus.OFFLINE, N_("Stopped"))
        self.stopped.emit()

    def _on_ingest_done(self, request_id: int, summary) -> None:
        batch_id = self._batch_for_request.pop(request_id, None)
        if batch_id is not None:
            self._queue.finish(batch_id, summary)
        self._settle(request_id, self.ingestFinished, summary, dispatch=False)
        if batch_id is not None:
            self.batchFinished.emit(self._queue.get(batch_id))
        self._dispatch_next()

    def _settle(self, request_id: int, signal: Signal, payload, dispatch: bool = True) -> None:
        self._pending.pop(request_id, None)
        if not self._pending:
            self.busyChanged.emit(False)
            self._set_status(ApplianceStatus.READY, N_("Ready"))
        signal.emit(request_id, payload)
        if dispatch:
            # A batch queued while a chat turn or a search ran starts as soon as the appliance is free
            self._dispatch_next()

    def _on_profile_ready(self, request_id: int, item) -> None:
        self._settle(request_id, self.profileSaved, item)

    def _on_source_deleted(self, request_id: int, source_id) -> None:
        self._settle(request_id, self.sourceDeleted, source_id)

    def _on_failed(self, request_id: int, message: str, error) -> None:
        if isinstance(error, RequestCancelledError):
            # Asked for, not failed: the view puts the request back to edit rather than showing an error
            self._pending.pop(request_id, None)
            if not self._pending:
                self.busyChanged.emit(False)
                self._set_status(ApplianceStatus.READY, N_("Cancelled"))
            self.cancelled.emit(request_id)
            self._dispatch_next()
            return
        was_boot = self._status is ApplianceStatus.BOOTING
        self._pending.pop(request_id, None)
        batch_id = self._batch_for_request.pop(request_id, None)
        if batch_id is not None:
            self._queue.fail(batch_id, message)
        if not self._pending:
            self.busyChanged.emit(False)
            self._set_status(
                ApplianceStatus.ERROR if was_boot else ApplianceStatus.READY,
                message if was_boot else "Ready",
            )
        self.failed.emit(request_id, message)
        if batch_id is not None:
            self.batchFinished.emit(self._queue.get(batch_id))
        if not was_boot:
            self._dispatch_next()

    # ---------- teardown ----------

    def stop(self, timeout_ms: int = 30000) -> bool:
        """
        Stops the engine and joins the worker thread. Returns False if the thread did not finish
        in time, which in practice means an ingestion is still running: those cannot be
        interrupted, so the caller has to decide whether to keep waiting.
        """
        if self._stopped:
            return True
        self._stopped = True
        # Nothing waiting may start now, and a running batch is asked to stop at its next checkpoint
        for batch in self._queue.visible():
            if batch.status is BatchStatus.WAITING:
                self._queue.cancel(batch.batch_id)
        running = self._queue.running()
        if running is not None:
            self._queue.request_stop(running.batch_id)
            self._gateway.request_ingest_stop()
        # The reader first: a history read is short, and it must not outlive the engine it reads through.
        self._reader_thread.quit()
        self._reader_thread.wait(min(timeout_ms, 10000))
        # A check is short (yt-dlp's socket timeout is 30 s); a hung one must not hold up closing the app
        self._checker_thread.quit()
        self._checker_thread.wait(min(timeout_ms, 5000))
        self._shutdownRequested.emit()
        finished = self._thread.wait(timeout_ms)
        if not finished:
            logger.warning(
                "Engine worker did not finish within %sms; a batch job is likely still running.",
                timeout_ms,
            )
        self._set_status(ApplianceStatus.OFFLINE, N_("Stopped"))
        return finished
