# Canvas: desktop_main_window_v1
# Path: frontend/izvoria_desktop/ui/main_window.py

"""
The shell: sidebar, the four views, the status bar, starting and stopping the appliance, and the
shutdown choreography.

The close path is the subtle part. Blocking the GUI thread inside `closeEvent` to wait for the
engine would stop the event loop that has to deliver the worker's reply, so the close is deferred:
ignore the event, show that we are stopping, and close again once the engine is actually down.
"""

import logging
import uuid
from typing import Dict, Optional

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtGui import QActionGroup, QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QMenu,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from izvoria_desktop.domain.entities import (
    ChatMessage,
    IngestBatchSpec,
    IngestionSummary,
    QueuedBatch,
    ProgressTick,
    SearchOutcome,
    StatusSnapshot,
)
from izvoria_desktop.domain.enums import ApplianceStatus, BatchStatus, ChatMode, IngestMode, SearchMode
from izvoria_desktop.service.engine_bridge import EngineBridge
from izvoria_desktop.service.log_relay import LogRelay
from izvoria_desktop.ui import appearance, icons, theme
from izvoria_desktop.ui import translate as tl
from izvoria_desktop.ui.views.chat_view import ChatView
from izvoria_desktop.ui.views.ingest_view import IngestView
from izvoria_desktop.ui.views.library_view import LibraryView
from izvoria_desktop.ui.views.report_view import ReportView
from izvoria_desktop.ui.views.search_view import SearchView
from izvoria_desktop.ui.widgets.status_bar import StatusBar, status_label
from izvoria_desktop.utils import i18n
from izvoria_desktop.utils.i18n import N_, tr

logger = logging.getLogger(__name__)

# The nav button id IS the QStackedWidget index, so this order must match the views added in _build.
_NAV = (N_("Chat"), N_("Search"), N_("Ingest"), N_("Report"), N_("Library"))


class MainWindow(QMainWindow):
    def __init__(
        self,
        bridge: EngineBridge,
        log_relay: LogRelay,
        stub_mode: bool = False,
    ):
        super().__init__()
        self._bridge = bridge
        self._relay = log_relay
        self._stub_mode = stub_mode
        self._shutdown_done = False
        self._closing = False
        # The view that asked for each chat, search or outline in flight: its Cancel button, and where the
        # result, failure or cancel goes back to even if the user has switched views since
        self._live_owner: Dict[int, object] = {}

        tl.title(self, lambda: "Izvoria" + (f"  —  {tr('stub mode')}" if stub_mode else ""))
        self.resize(1440, 900)

        self._build()
        self._paint_icons()
        self._connect()
        self._ingest.set_languages(self._bridge.languages, self._bridge.active_language)
        self._ingest.set_links_available(self._bridge.links_available)
        self._show_active_language(self._bridge.active_language)
        self._offer_glossaries(self._bridge.active_language)
        try:
            self._ingest.set_accepted_suffixes(self._bridge.accepted_suffixes())
        except Exception as exc:   # configuration only; the picker still works without the file filter
            logger.warning(f"File kinds unavailable: {exc}")

    # ---------- construction ----------

    def _build(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        body.addWidget(self._sidebar())

        self._views = QStackedWidget()
        self._chat = ChatView()
        self._search = SearchView()
        self._ingest = IngestView()
        self._report = ReportView()
        self._library = LibraryView()
        for view in (self._chat, self._search, self._ingest, self._report, self._library):
            self._views.addWidget(view)
        body.addWidget(self._views, stretch=1)

        root.addLayout(body, stretch=1)

        self._status = StatusBar()
        root.addWidget(self._status)

        self.setCentralWidget(central)

    def _sidebar(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("Sidebar")
        frame.setFixedWidth(228)

        layout = QVBoxLayout(frame)
        layout.setContentsMargins(0, 22, 0, 16)
        layout.setSpacing(2)

        brand_row = QHBoxLayout()
        brand_row.setContentsMargins(20, 0, 14, 0)
        brand_box = QVBoxLayout()
        brand_box.setSpacing(2)
        brand = QLabel("Izvoria")
        brand.setProperty("role", "brand")
        brand_box.addWidget(brand)
        brand_box.addWidget(tl.label("On-premise appliance", role="subtle"))
        brand_row.addLayout(brand_box, stretch=1)

        # The display language: what the app's own text is written in. Separate from "Answer in" below, which
        # is the appliance's language; like the light/dark toggle, it is pure presentation and works any time.
        self._display_language = QToolButton()
        self._display_language.setObjectName("ModeToggle")
        self._display_language.setCursor(Qt.CursorShape.PointingHandCursor)
        self._display_language.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self._display_language)
        group = QActionGroup(menu)
        group.setExclusive(True)
        self._display_actions = {}
        for language in i18n.available():
            action = menu.addAction(language.name)
            action.setCheckable(True)
            action.setChecked(language.code == i18n.current())
            action.triggered.connect(lambda _checked=False, code=language.code: self.set_display_language(code))
            group.addAction(action)
            self._display_actions[language.code] = action
        self._display_language.setMenu(menu)
        tl.text(self._display_language, lambda: i18n.current().upper())
        tl.tooltip(self._display_language, "Display language")
        brand_row.addWidget(self._display_language, alignment=Qt.AlignmentFlag.AlignTop)

        # Pure presentation, so it works at any time -- mid-ingestion included
        self._mode_toggle = QToolButton()
        self._mode_toggle.setObjectName("ModeToggle")
        self._mode_toggle.setIconSize(icons.ICON_SIZE)
        self._mode_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mode_toggle.clicked.connect(self._on_mode_toggled)
        brand_row.addWidget(self._mode_toggle, alignment=Qt.AlignmentFlag.AlignTop)
        layout.addLayout(brand_row)
        layout.addSpacing(26)

        section = tl.label(lambda: tr("Workspace").upper(), role="section")
        section.setContentsMargins(20, 0, 20, 6)
        layout.addWidget(section)

        self._nav = QButtonGroup(self)
        self._nav.setExclusive(True)
        for index, label in enumerate(_NAV):
            button = QPushButton()
            tl.text(button, label)
            button.setProperty("role", "nav")
            button.setCheckable(True)
            button.setChecked(index == 0)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            self._nav.addButton(button, index)
            layout.addWidget(button)

        layout.addStretch(1)
        layout.addWidget(self._appliance_card())

        if self._stub_mode:
            # Developer-only (--stub), so it is not translated
            note = tl.label(tl.plain("Stub gateway — no GPU, no database, canned answers."), role="subtle")
            note.setWordWrap(True)
            note.setContentsMargins(20, 10, 20, 0)
            layout.addWidget(note)

        return frame

    def _appliance_card(self) -> QWidget:
        """The appliance's own controls, grouped: what it is doing, its answer language, start and stop."""
        holder = QWidget()
        holder.setObjectName("SidebarBlock")
        outer = QVBoxLayout(holder)
        outer.setContentsMargins(12, 0, 12, 0)

        card = QFrame()
        card.setObjectName("ApplianceCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(8)

        state_row = QHBoxLayout()
        state_row.setSpacing(8)
        self._card_dot = QLabel("●")
        state_row.addWidget(self._card_dot)
        self._card_state = QLabel()
        self._card_state.setProperty("role", "strong")
        state_row.addWidget(self._card_state, stretch=1)
        layout.addLayout(state_row)
        layout.addSpacing(2)

        answer_label = tl.label("Answer in")
        answer_label.setProperty("role", "subtle")
        layout.addWidget(answer_label)
        self._language = QComboBox()
        for option in self._bridge.languages:
            self._language.addItem(option.name, option.code)
        tl.tooltip(self._language, "The language answers and reports are written in. Search covers material in "
                                   "every language, and excerpts are always quoted in their own. Switching takes a "
                                   "few seconds.")
        # Switching rebuilds the engine, so it waits until one is running
        self._language.setEnabled(False)
        self._language.currentIndexChanged.connect(self._on_language_chosen)
        layout.addWidget(self._language)
        layout.addSpacing(4)

        self._start_button = QPushButton()
        tl.text(self._start_button, "Start appliance")
        self._start_button.setProperty("role", "primary")
        self._start_button.clicked.connect(self._bridge.boot)
        layout.addWidget(self._start_button)

        self._stop_button = QPushButton()
        tl.text(self._stop_button, "Stop appliance")
        self._stop_button.setProperty("role", "danger-outline")
        self._stop_button.clicked.connect(self._on_stop_clicked)
        self._stop_button.setVisible(False)
        layout.addWidget(self._stop_button)

        outer.addWidget(card)
        self._apply_card_status(self._bridge.status)
        return holder

    def _paint_icons(self) -> None:
        """The mode toggle's icon is a pixmap in the palette's colours, so it is redrawn whenever the mode changes."""
        p = theme.PALETTE
        # Shows where a click goes, not where you are
        target = "light" if theme.MODE == "dark" else "dark"
        self._mode_toggle.setIcon(icons.nav_icon("sun" if target == "light" else "moon",
                                                 p.sidebar_muted, p.sidebar_text))
        tl.tooltip(self._mode_toggle, "Switch to light mode" if target == "light" else "Switch to dark mode")

    @Slot()
    def _on_mode_toggled(self) -> None:
        self.set_mode("light" if theme.MODE == "dark" else "dark")

    def set_mode(self, mode: str) -> None:
        """
        Switches light/dark in place. The stylesheet repaints most of the window; the few widgets that bake a
        colour into rich text or a pixmap at build time expose apply_theme() and redraw themselves.
        """
        if mode == theme.MODE:
            return
        theme.use(mode)
        theme.apply_to(QApplication.instance())
        self._paint_icons()
        self._apply_card_status(self._bridge.status)
        for widget in self.findChildren(QWidget):
            apply_theme = getattr(widget, "apply_theme", None)
            if callable(apply_theme):
                apply_theme()
        appearance.save_mode(mode)

    def set_display_language(self, code: str) -> None:
        """
        Switches the language of the app's own text in place, at any time. Every string was set through
        `ui/translate.py`, which replays it in the new language -- headings, dynamic lines and history alike.
        The answer language is untouched: it belongs to the appliance, and has its own picker.
        """
        if code == i18n.current():
            return
        i18n.use(code)
        tl.retranslate_all()
        for language_code, action in self._display_actions.items():
            action.setChecked(language_code == code)
        appearance.save_display_language(code)

    def _connect(self) -> None:
        self._nav.idClicked.connect(self._views.setCurrentIndex)
        self._nav.idClicked.connect(self._on_nav)

        # Ingestion queue and glossaries
        self._ingest.glossaryOptionsWanted.connect(self._offer_glossaries)
        self._ingest.glossaryChosen.connect(self._bridge.remember_glossary)
        self._ingest.glossaryImportRequested.connect(self._on_glossary_import)
        self._ingest.batchCancelRequested.connect(self._bridge.cancel_batch)
        self._ingest.batchStopRequested.connect(self._bridge.stop_batch)
        self._ingest.batchDismissRequested.connect(self._bridge.dismiss_batch)
        self._bridge.queueChanged.connect(self._ingest.set_queue)
        self._bridge.batchStarted.connect(self._on_batch_started)
        self._bridge.batchFinished.connect(self._on_batch_finished)

        # Library
        self._library.refreshRequested.connect(self._bridge.list_library)
        self._library.profileEditRequested.connect(self._bridge.edit_source_profile)
        self._library.deleteRequested.connect(self._bridge.delete_source)
        self._bridge.libraryListed.connect(self._library.set_items)
        self._bridge.profileSaved.connect(lambda _rid, item: self._library.apply_saved(item))
        self._bridge.sourceDeleted.connect(lambda _rid, source_id: self._library.remove(source_id))

        # Reports: rename and PDF
        self._report.renameRequested.connect(self._bridge.rename_report)
        self._report.pdfRequested.connect(self._bridge.export_report_pdf)
        self._bridge.reportRenamed.connect(self._report.show_renamed)
        self._bridge.reportPdfReady.connect(self._report.write_pdf)

        self._chat.chatRequested.connect(self._on_chat_requested)
        self._search.searchRequested.connect(self._on_search_requested)
        self._ingest.ingestRequested.connect(self._on_ingest_requested)
        self._ingest.linksCheckRequested.connect(self._bridge.check_links)
        self._ingest.linkIngestRequested.connect(self._on_link_ingest_requested)
        self._bridge.linksChecked.connect(self._ingest.show_link_check)
        self._bridge.linkCheckFailed.connect(self._ingest.show_link_check_failure)
        self._report.planRequested.connect(self._on_report_plan_requested)
        self._report.reportRequested.connect(self._on_report_requested)
        self._report.cancelRequested.connect(self._on_report_cancel_requested)
        self._report.resumeRequested.connect(self._on_report_resume_requested)

        # Cancel for a mistyped question, search or outline: the button, or Esc on the view that asked
        self._chat.cancelRequested.connect(self._on_live_cancel_requested)
        self._search.cancelRequested.connect(self._on_live_cancel_requested)
        self._report.planCancelRequested.connect(self._on_live_cancel_requested)
        self._bridge.cancelled.connect(self._on_cancelled)
        escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        escape.activated.connect(self._on_escape)

        # History: views ask, the bridge answers from its reader thread.
        self._chat.conversationChosen.connect(self._bridge.load_conversation)
        self._chat.conversationDeleteRequested.connect(self._on_conversation_delete_requested)
        self._search.savedSearchChosen.connect(self._bridge.load_search)
        self._search.savedSearchDeleteRequested.connect(self._bridge.delete_search)
        self._report.savedReportRequested.connect(self._bridge.load_report)
        self._report.savedPlanRequested.connect(self._bridge.load_report_plan)
        self._bridge.conversationsListed.connect(self._chat.set_conversations)
        self._bridge.conversationLoaded.connect(self._chat.show_conversation)
        self._bridge.searchesListed.connect(self._search.set_saved_searches)
        self._bridge.searchLoaded.connect(self._search.show_results)
        self._bridge.reportsListed.connect(self._report.set_reports)
        self._bridge.reportLoaded.connect(self._report.show_report)
        self._bridge.reportPlanLoaded.connect(self._report.show_plan)
        self._bridge.historyFailed.connect(self._on_history_failed)

        self._bridge.languageChanged.connect(self._show_active_language)
        self._bridge.booted.connect(self._on_booted)
        self._bridge.stopped.connect(self._on_stopped)
        self._bridge.chatFinished.connect(self._on_chat_finished)
        self._bridge.searchFinished.connect(self._on_search_finished)
        self._bridge.ingestFinished.connect(self._on_ingest_finished)
        self._bridge.reportPlanFinished.connect(self._on_report_plan_finished)
        self._bridge.reportFinished.connect(self._on_report_finished)
        self._bridge.progressTicked.connect(self._on_progress)
        self._bridge.statusChanged.connect(self._on_status)
        self._bridge.busyChanged.connect(self._on_busy)
        self._bridge.failed.connect(self._on_failed)


    # ---------- engine events ----------

    @Slot()
    def _on_booted(self) -> None:
        self._language.setEnabled(not self._bridge.is_busy)
        self._refresh_appliance_controls()
        self._refresh_history()

    @Slot()
    def _on_stop_clicked(self) -> None:
        self._bridge.stop_appliance()

    @Slot()
    def _on_stopped(self) -> None:
        """The engine is down but the window stays: what is on screen stays readable, history waits for a start."""
        tl.text(self._start_button, "Start appliance")
        self._language.setEnabled(False)
        for view in (self._chat, self._search, self._report):
            view.set_history_unavailable(N_("Start the appliance to see history."))
        self._library.set_unavailable(tr("Start the appliance to see the library."))
        self._refresh_appliance_controls()

    def _refresh_appliance_controls(self) -> None:
        """
        Start while the engine is down, Stop while it is up. Stop is refused, not merely hidden, while
        anything runs -- a chat turn, a search, an ingestion, a report, a language switch -- because each of
        them holds the engine it would tear down.
        """
        status = self._bridge.status
        engine_down = status in (ApplianceStatus.OFFLINE, ApplianceStatus.ERROR)
        self._start_button.setVisible(engine_down)
        self._start_button.setEnabled(engine_down)
        self._stop_button.setVisible(not engine_down)
        can_stop = self._bridge.can_stop
        self._stop_button.setEnabled(can_stop)
        tl.tooltip(
            self._stop_button,
            "Stops the appliance. Start it again at any time."
            if can_stop else
            "Wait for the current job to finish before stopping the appliance.",
        )
        self._apply_card_status(status)

    def _apply_card_status(self, status: ApplianceStatus) -> None:
        colour = theme.STATUS_COLOURS.get(status.value, theme.TEXT_MUTED)
        self._card_dot.setStyleSheet(f"color: {colour}; font-size: 13px;")
        tl.text(self._card_state, lambda: status_label(status))

    @Slot(str)
    def _show_active_language(self, code: str) -> None:
        """Every picker and header follows the engine's language, including a switch an ingest or resume made."""
        index = self._language.findData(code)
        if index >= 0 and index != self._language.currentIndex():
            self._language.blockSignals(True)
            self._language.setCurrentIndex(index)
            self._language.blockSignals(False)
        name = self._bridge.language_name(code)
        for view in (self._chat, self._search, self._report):
            view.set_answer_language(name)
        self._ingest.select_language(code)

    @Slot(int)
    def _on_language_chosen(self, _index: int) -> None:
        # Rebuilt from the combo's QVariant at the boundary, like every other combo in the app
        code = str(self._language.currentData())
        if self._bridge.switch_language(code) is None:
            # Refused (busy) or already active: the picker goes back to what the engine actually runs
            self._show_active_language(self._bridge.active_language)

    def _refresh_history(self) -> None:
        """Each list is one indexed read; refreshing all three after any change keeps them simple and right."""
        if not self._bridge.history_available:
            return
        self._bridge.list_conversations()
        self._bridge.list_searches()
        self._bridge.list_reports()
        self._bridge.list_library()

    def show_ingest(self) -> None:
        """Brings the Ingest view (and its queue) forward, with its nav button checked."""
        index = self._views.indexOf(self._ingest)
        self._views.setCurrentIndex(index)
        button = self._nav.button(index)
        if button is not None:
            button.setChecked(True)

    @Slot(int)
    def _on_nav(self, index: int) -> None:
        if self._views.widget(index) is self._library and self._bridge.history_available:
            self._bridge.list_library()

    @Slot(str, str)
    def _on_history_failed(self, method: str, message: str) -> None:
        listing = {
            "list_conversations": self._chat,
            "list_searches": self._search,
            "list_reports": self._report,
            "list_library": self._library,
        }.get(method)
        if method == "list_library":
            self._library.set_unavailable(tr("The library could not be loaded: {reason}", reason=message))
            return
        if listing is not None:
            listing.set_history_unavailable(tr("History could not be loaded: {reason}", reason=message))
            return
        owner = self._chat if "conversation" in method else self._search if "search" in method else self._report
        owner.show_failure(message)

    @Slot(object)
    def _on_status(self, snapshot: StatusSnapshot) -> None:
        self._status.apply(snapshot)
        if snapshot.status is ApplianceStatus.ERROR:
            tl.text(self._start_button, "Retry start")
        self._refresh_appliance_controls()

    @Slot(bool)
    def _on_busy(self, busy: bool) -> None:
        # Ingestion locks the hardware, so live views must refuse input for its whole duration,
        # not merely look disabled.
        ingesting = self._bridge.is_ingesting
        self._chat.set_busy(busy)
        self._search.set_busy(busy)
        self._ingest.set_busy(busy)
        self._report.set_busy(busy)
        self._library.set_busy(busy)
        self._language.setEnabled(not busy and self._bridge.status is not ApplianceStatus.OFFLINE
                                  and self._bridge.status is not ApplianceStatus.ERROR)
        self._refresh_appliance_controls()
        if ingesting:
            self._views.setCurrentWidget(self._ingest)
        elif self._bridge.is_researching:
            # A report holds the GPU for tens of minutes. Showing its progress beats leaving the user
            # on a chat view that silently refuses to answer.
            self._views.setCurrentWidget(self._report)

    @Slot(int, object)
    def _on_chat_finished(self, request_id: int, message: ChatMessage) -> None:
        self._end_live(request_id)
        self._chat.add_message(message)
        self._bridge.list_conversations()

    @Slot(int, object)
    def _on_search_finished(self, request_id: int, outcome: SearchOutcome) -> None:
        self._end_live(request_id)
        self._search.show_results(outcome)
        self._bridge.list_searches()

    @Slot(int, object)
    def _on_ingest_finished(self, _request_id: int, summary: IngestionSummary) -> None:
        """Shown by _on_batch_finished, which knows the batch; the library has new files either way."""
        if self._bridge.history_available:
            self._bridge.list_library()

    @Slot(object)
    def _on_batch_started(self, batch: QueuedBatch) -> None:
        self._ingest.start_run(videos=len(batch.spec.videos), mode=batch.spec.mode, label=batch.spec.label)

    @Slot(object)
    def _on_batch_finished(self, batch: Optional[QueuedBatch]) -> None:
        if batch is None:
            return
        if batch.summary is not None:
            self._ingest.show_summary(batch.summary)
        elif batch.status is BatchStatus.FAILED:
            self._ingest.show_failure(batch.error)

    @Slot(str)
    def _offer_glossaries(self, language: str) -> None:
        try:
            self._ingest.set_glossaries(language, self._bridge.glossary_options(language),
                                        self._bridge.default_glossary(language))
        except Exception as exc:
            logger.warning(f"Glossaries unavailable for {language}: {exc}")
            self._ingest.set_glossaries(language, [], None)

    @Slot(str, str)
    def _on_glossary_import(self, language: str, path: str) -> None:
        try:
            option = self._bridge.import_glossary(language, path)
        except Exception as exc:
            message = getattr(exc, "user_message", None) or str(exc)
            self._ingest.show_glossary_problem(tr("The glossary was not imported: {reason}", reason=message))
            return
        self._bridge.remember_glossary(language, option.key)
        self._offer_glossaries(language)

    @Slot(object)
    def _on_progress(self, tick: ProgressTick) -> None:
        # Routed, not broadcast. One listener sees every job in the process, so a report's ticks would
        # otherwise drive the ingestion counters and vice versa.
        if self._bridge.is_researching:
            self._report.apply_tick(tick)
        else:
            self._ingest.apply_tick(tick)

    @Slot(int, str)
    def _on_failed(self, request_id: int, message: str) -> None:
        self._end_live(request_id)
        current = self._views.currentWidget()
        if current is self._chat:
            self._chat.show_failure(message)
        elif current is self._search:
            self._search.show_failure(message)
        elif current is self._ingest:
            self._ingest.show_failure(message)
        elif current is self._report:
            self._report.show_failure(message)
        elif current is self._library:
            self._library.show_failure(message)
        self._status.apply(StatusSnapshot(status=self._bridge.status, detail=message))
        # A failed run still changed something worth listing (a report now FAILED, for one).
        self._refresh_history()

    @Slot(int, object)
    def _on_report_plan_finished(self, request_id: int, plan) -> None:
        self._end_live(request_id)
        self._report.show_plan(plan)
        self._bridge.list_reports()

    @Slot(int, object)
    def _on_report_finished(self, _request_id: int, report) -> None:
        self._report.show_report(report)
        self._bridge.list_reports()

    # ---------- view requests ----------

    @Slot(str, object, object, int)
    def _on_chat_requested(
        self, prompt: str, session_id: uuid.UUID, mode: ChatMode, limit: int
    ) -> None:
        self._begin_live(self._bridge.send_chat(prompt, session_id, mode, limit), self._chat)

    @Slot(object)
    def _on_conversation_delete_requested(self, session_id: uuid.UUID) -> None:
        if self._bridge.delete_conversation(session_id) is not None:
            self._chat.forget_conversation(session_id)

    @Slot(str, object, int)
    def _on_search_requested(self, prompt: str, mode: SearchMode, limit: int) -> None:
        self._begin_live(self._bridge.run_search(prompt, mode, limit), self._search)

    @Slot(str, object)
    def _on_report_plan_requested(self, topic: str, mode) -> None:
        # Mirrors the ingest path: the view only switches state once the request is accepted, so a
        # refusal (appliance busy) leaves the outline the user was working with intact.
        request_id = self._bridge.plan_report(topic, mode)
        if request_id is not None:
            self._report.start_planning(topic)
            self._begin_live(request_id, self._report)

    @Slot(object, object)
    def _on_report_requested(self, plan, mode) -> None:
        if self._bridge.run_report(plan, mode) is not None:
            self._report.start_run(plan)

    # ---------- cancelling a chat, search or outline ----------

    def _begin_live(self, request_id: Optional[int], view) -> None:
        """A refused request (None) never got a Cancel button: there is nothing running to stop."""
        if request_id is None:
            return
        self._live_owner[request_id] = view
        view.set_cancellable(True)

    def _end_live(self, request_id: int) -> Optional[object]:
        view = self._live_owner.pop(request_id, None)
        if view is not None:
            view.set_cancellable(False)
        return view

    @Slot()
    def _on_live_cancel_requested(self) -> None:
        """Straight to the bridge, on this thread, like a report's Stop: the worker is busy with the call."""
        if not self._bridge.request_live_cancel():
            # Already finished, or nothing the engine could stop: the result (or error) arrives as usual
            for view in self._live_owner.values():
                view.set_cancellable(False)

    @Slot()
    def _on_escape(self) -> None:
        current = self._views.currentWidget()
        if current in self._live_owner.values():
            current.cancel()

    @Slot(int)
    def _on_cancelled(self, request_id: int) -> None:
        view = self._end_live(request_id)
        if view is self._chat:
            self._chat.show_cancelled()
        elif view is self._search:
            self._search.show_cancelled()
        elif view is self._report:
            self._report.show_plan_cancelled()
            # Scoping that finished just as it was cancelled left a report marked stopped
            self._bridge.list_reports()

    @Slot(object)
    def _on_report_cancel_requested(self, report_id) -> None:
        """
        Straight to the bridge, which calls the gateway on THIS thread rather than queueing.

        The worker is busy running the report being stopped, so a queued cancel would only arrive once
        the run it was meant to interrupt had already finished.
        """
        self._bridge.request_report_cancel(report_id)

    @Slot(object)
    def _on_report_resume_requested(self, report_id) -> None:
        if self._bridge.resume_report(report_id) is not None:
            self._report.start_resume(report_id)

    @Slot(object)
    def _on_ingest_requested(self, spec: IngestBatchSpec) -> None:
        """Queued; the run view follows when the bridge starts the batch (batchStarted)."""
        if self._bridge.enqueue_ingest(spec) is not None:
            self._ingest.batch_accepted()

    @Slot(object, str)
    def _on_link_ingest_requested(self, videos: list, language: str) -> None:
        self._bridge.start_link_ingest(videos, language, self._ingest.glossary_key_for(IngestMode.VIDEO))

    # ---------- shutdown ----------

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._shutdown_done:
            event.accept()
            return

        if (self._bridge.is_ingesting or self._bridge.has_queued_work or self._bridge.is_researching) \
                and not self._confirm_force_quit():
            event.ignore()
            return

        if self._closing:
            # A second close while the first is still in progress: let it through rather than
            # trapping the user in a window that will not shut.
            event.accept()
            return

        # Refuse this close and finish the job on the next turn of the event loop.
        #
        # Two reasons it cannot be done inline. Calling self.close() from inside closeEvent is
        # reentrant and leaves the widget half-closed -- the event loop then never exits. And
        # stopping the engine blocks the GUI thread, so doing it here freezes the window mid-close
        # instead of showing that it is shutting down.
        self._closing = True
        event.ignore()
        self._status.apply(StatusSnapshot(
            status=ApplianceStatus.OFFLINE, detail="Stopping the appliance…"
        ))
        self.setEnabled(False)
        self._relay.detach()
        QTimer.singleShot(0, self._finish_shutdown)

    def _finish_shutdown(self) -> None:
        """Runs after closeEvent has unwound, so close() here is a fresh, non-reentrant close."""
        finished = self._bridge.stop(timeout_ms=30000)
        if not finished:
            logger.warning("Engine did not stop cleanly; closing anyway.")
        self._shutdown_done = True
        self.close()
        # Don't rely on quitOnLastWindowClosed: a stray dialog or a hidden top-level window would
        # keep the loop alive and the process would never exit.
        QApplication.instance().quit()

    def _confirm_force_quit(self) -> bool:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        researching = self._bridge.is_researching
        box.setWindowTitle(tr("Report in progress") if researching else tr("Adding material"))
        box.setText(
            tr("A report is being written.")
            if researching else
            tr("Material is being added, and batches may be waiting their turn.")
        )
        box.setInformativeText(
            tr("Quitting now stops it partway. Some files may be left half-added and will need to be "
               "added again.")
            if researching else
            tr("Quitting stops the running batch: the files it had not indexed yet are removed again, and the "
               "waiting batches are dropped. Material from earlier batches is kept.")
        )
        keep = box.addButton(tr("Keep running"), QMessageBox.ButtonRole.RejectRole)
        box.addButton(tr("Quit anyway"), QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(keep)
        box.exec()
        return box.clickedButton() is not keep
