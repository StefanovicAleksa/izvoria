# Canvas: desktop_ingest_view_v1
# Path: frontend/izvoria_desktop/ui/views/ingest_view.py

"""
Point the appliance at files and folders and watch it work.

A batch is any mix of files and folders of one kind (picked, typed or dropped onto the view), in one language, with
a glossary for Video and Audio. Batches queue: one runs, the rest wait their turn in the list below, where a waiting
batch can be cancelled, the running one stopped, and a finished one cleared.

Progress is shown as a few general steps (preparing, analyzing, contextualizing, indexing), each with its own
bar -- never the engine's internal jobs or its log. `utils/progress_stages.py` folds jobs into steps.

Stopping is honest about what it keeps: a batch works phase by phase across all its files and indexes them last,
so the files it had not indexed yet are removed again, which before the indexing step is the whole batch.

Where yt-dlp is installed, a Video batch can also come from YouTube links (data/youtube_links.py): "Check links"
lists the videos they hold, the user unticks any they don't want, and the batch downloads them first.
"""

import time
import uuid
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Set

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from izvoria_desktop.domain.entities import (
    GlossaryOption, IngestBatchSpec, IngestionSummary, LanguageOption, LinkCheck, ProgressTick, QueuedBatch,
    YouTubeVideo,
)
from izvoria_desktop.domain.enums import BatchStatus, IngestMode, JobProgressState
from izvoria_desktop.ui import translate as tl
from izvoria_desktop.ui.widgets.stage_list import StageList
from izvoria_desktop.utils.error_mapper import file_label, file_problem
from izvoria_desktop.utils.formatting import duration
from izvoria_desktop.utils.i18n import N_, tr, tr_n
from izvoria_desktop.utils.progress_stages import DOWNLOADING, JOBS_PER_STAGE, PREPARING, stage_for, stages_for

_SILENCE_WARN_SECONDS = 90
_GLOSSARY_MODES = (IngestMode.VIDEO, IngestMode.AUDIO)

_KIND_NAMES = {
    "video": N_("videos"), "audio": N_("recordings"), "document": N_("documents"), "image": N_("images"),
    "other": N_("other files"),
}

_BATCH_STATUS = {
    BatchStatus.WAITING: N_("Waiting"),
    BatchStatus.RUNNING: N_("Running"),
    BatchStatus.STOPPING: N_("Stopping…"),
    BatchStatus.DONE: N_("Finished"),
    BatchStatus.STOPPED: N_("Stopped"),
    BatchStatus.FAILED: N_("Failed"),
    BatchStatus.CANCELLED: N_("Cancelled"),
}

_MODE_NAMES = {
    IngestMode.VIDEO: N_("Video"), IngestMode.AUDIO: N_("Audio"),
    IngestMode.DOCUMENT: N_("Documents"), IngestMode.IMAGE: N_("Images"),
}


class IngestView(QWidget):
    ingestRequested = Signal(object)             # IngestBatchSpec
    linksCheckRequested = Signal(object)         # List[str], one per link typed
    linkIngestRequested = Signal(object, str)    # List[YouTubeVideo], language code
    glossaryOptionsWanted = Signal(str)          # language code: the main window answers with set_glossaries
    glossaryChosen = Signal(str, str)            # language code, glossary key (to remember it)
    glossaryImportRequested = Signal(str, str)   # language code, path of a glossary JSON
    batchCancelRequested = Signal(int)           # batch id (a waiting batch)
    batchStopRequested = Signal(int)             # batch id (the running batch; already confirmed)
    batchDismissRequested = Signal(int)          # batch id (a finished batch)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._run_mode = IngestMode.VIDEO
        self._links_available = False
        self._busy = False
        self._checking = False
        self._found: List[YouTubeVideo] = []
        self._run_videos = 0   # videos a link batch downloads; 0 for a folder
        self._files: Set[uuid.UUID] = set()
        self._done_in_stage: Dict[str, int] = {}
        self._started_at: Optional[float] = None
        self._last_signal_at = time.monotonic()
        self._suffixes: Dict[IngestMode, FrozenSet[str]] = {}
        self._glossary_language = ""
        self._build()
        self.setAcceptDrops(True)

        self._silence_timer = QTimer(self)
        self._silence_timer.setInterval(5000)
        self._silence_timer.timeout.connect(self._check_silence)

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)

        layout.addWidget(tl.label("Ingest", role="heading"))

        blurb = tl.label(
            "Adds a folder of material to the archive so it can be searched and cited. Large batches take a "
            "while, and chat and search are unavailable until it finishes.",
            role="subtle",
        )
        blurb.setWordWrap(True)
        layout.addWidget(blurb)

        # ---- what to add: files and folders, picked, typed or dropped ----
        targets_row = QHBoxLayout()
        targets_row.setSpacing(8)
        self._path = QLineEdit()
        tl.placeholder(self._path, "Type or paste a file or folder path, or drop files here…")
        self._path.returnPressed.connect(self._on_add_typed)
        targets_row.addWidget(self._path, stretch=1)
        add_files = QPushButton()
        tl.text(add_files, "Add files…")
        add_files.clicked.connect(self._on_add_files)
        targets_row.addWidget(add_files)
        browse = QPushButton()
        tl.text(browse, "Add folder…")
        browse.clicked.connect(self._on_browse)
        targets_row.addWidget(browse)
        layout.addLayout(targets_row)

        self._targets = QListWidget()
        self._targets.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._targets.setMaximumHeight(110)
        self._targets.setVisible(False)
        layout.addWidget(self._targets)

        targets_tools = QHBoxLayout()
        self._targets_note = QLabel("")
        self._targets_note.setProperty("role", "subtle")
        self._targets_note.setWordWrap(True)
        targets_tools.addWidget(self._targets_note, stretch=1)
        self._remove_targets = QPushButton()
        tl.text(self._remove_targets, "Remove selected")
        self._remove_targets.clicked.connect(self._on_remove_targets)
        self._remove_targets.setVisible(False)
        targets_tools.addWidget(self._remove_targets)
        self._clear_targets = QPushButton()
        tl.text(self._clear_targets, "Clear")
        self._clear_targets.clicked.connect(self._on_clear_targets)
        self._clear_targets.setVisible(False)
        targets_tools.addWidget(self._clear_targets)
        layout.addLayout(targets_tools)

        # ---- how to read them ----
        picker = QHBoxLayout()
        picker.setSpacing(8)

        self._mode = QComboBox()
        for mode in (IngestMode.VIDEO, IngestMode.AUDIO, IngestMode.DOCUMENT, IngestMode.IMAGE):
            self._mode.addItem("", mode)
        tl.items(self._mode, [
            "Video", "Audio",
            lambda: tr("Documents & books ({types})", types="PDF, DOCX, EPUB, TXT, MD, HTML, RTF"),
            lambda: tr("Images ({types})", types="JPG, PNG, TIFF, WebP"),
        ])
        tl.tooltip(self._mode, "What the files are. Recordings are cited by time, documents by page, line or "
                               "section, and images as a whole. Files of another kind in a folder are left out.")
        self._mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self._mode.setMinimumContentsLength(16)
        picker.addWidget(self._mode)

        # Filled from the appliance's language packs by set_languages()
        self._language = QComboBox()
        tl.tooltip(self._language, "The language spoken or written in these files. A recording in a different "
                                   "language is skipped rather than processed in the wrong one.")
        picker.addWidget(tl.label("Language of these files:"))
        picker.addWidget(self._language)

        self._glossary_caption = tl.label("Glossary:")
        picker.addWidget(self._glossary_caption)
        self._glossary = QComboBox()
        tl.tooltip(self._glossary, "The vocabulary the transcription listens for and corrects to: names, products "
                                   "and jargon of the field. Remembered for each language.")
        self._glossary.setMinimumContentsLength(14)
        self._glossary.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self._glossary.activated.connect(self._on_glossary_chosen)
        picker.addWidget(self._glossary)
        self._import_glossary = QPushButton()
        tl.text(self._import_glossary, "Import…")
        tl.tooltip(self._import_glossary, "Adds a glossary JSON file (base_terms and sub_domains). It is checked "
                                          "first, the same way the web version checks one.")
        self._import_glossary.clicked.connect(self._on_import_glossary)
        picker.addWidget(self._import_glossary)

        picker.addStretch(1)
        self._start = QPushButton()
        tl.text(self._start, "Start ingestion")
        self._start.setProperty("role", "primary")
        self._start.clicked.connect(self._on_start)
        picker.addWidget(self._start)

        layout.addLayout(picker)

        self._queue = _QueuePanel()
        self._queue.cancelRequested.connect(self.batchCancelRequested)
        self._queue.stopRequested.connect(self._on_stop_requested)
        self._queue.dismissRequested.connect(self.batchDismissRequested)
        self._queue.setVisible(False)
        layout.addWidget(self._queue)

        self._links = self._build_links()
        self._links.setVisible(False)
        layout.addWidget(self._links)
        self._mode.currentIndexChanged.connect(self._show_links_if_video)
        self._mode.currentIndexChanged.connect(self._on_mode_changed)
        self._language.currentIndexChanged.connect(self._on_language_changed)

        self._phase_label = tl.label("Add files or folders and start. Progress appears here.", role="subtle")
        layout.addWidget(self._phase_label)

        self._stages = StageList()
        self._stages.setVisible(False)
        layout.addWidget(self._stages)

        # Shown for the whole run: the longest steps report only as each file finishes, so a bar can hold still
        # for a long time, and the natural reaction to that -- closing the app -- is the one that does harm.
        self._patience = tl.label(
            "Some steps take considerably longer than others, especially with long recordings or large "
            "documents, and a bar may stay in place for several minutes while work continues in the "
            "background. This is expected: there is no need to restart the appliance or close the app. "
            "Progress will move on as each file is completed.",
            role="notice",
        )
        self._patience.setWordWrap(True)
        self._patience.setVisible(False)
        layout.addWidget(self._patience)

        self._note = QLabel("")
        self._note.setProperty("role", "subtle")
        self._note.setWordWrap(True)
        layout.addWidget(self._note)

        self._report = _ReportCard()
        self._report.setVisible(False)
        layout.addWidget(self._report)

        layout.addStretch(1)

    def _build_links(self) -> QFrame:
        card = QFrame()
        card.setProperty("role", "card")
        box = QVBoxLayout(card)
        box.setContentsMargins(18, 14, 18, 14)
        box.setSpacing(8)

        box.addWidget(tl.label("Or add videos from YouTube", role="subtle"))

        self._link_text = QPlainTextEdit()
        tl.placeholder(self._link_text, "Paste YouTube links, one per line: single videos or whole playlists")
        self._link_text.setMaximumHeight(72)
        self._link_text.textChanged.connect(self._refresh_link_buttons)
        box.addWidget(self._link_text)

        row = QHBoxLayout()
        row.setSpacing(8)
        self._check_links = QPushButton()
        tl.text(self._check_links, "Check links")
        tl.tooltip(self._check_links, "Lists the videos the links hold without downloading anything.")
        self._check_links.clicked.connect(self._on_check_links)
        row.addWidget(self._check_links)
        self._links_note = QLabel("")
        self._links_note.setProperty("role", "subtle")
        self._links_note.setWordWrap(True)
        row.addWidget(self._links_note, stretch=1)
        box.addLayout(row)

        self._video_list = QListWidget()
        self._video_list.setVisible(False)
        self._video_list.setMaximumHeight(220)
        self._video_list.itemChanged.connect(lambda _item: self._refresh_link_buttons())
        box.addWidget(self._video_list)
        tl.on_retranslate(self, "video_list", self._retitle_videos)

        self._links_problems = QLabel("")
        self._links_problems.setWordWrap(True)
        self._links_problems.setProperty("role", "banner-warning")
        self._links_problems.setVisible(False)
        box.addWidget(self._links_problems)

        add_row = QHBoxLayout()
        add_row.addStretch(1)
        self._add_videos = QPushButton()
        tl.text(self._add_videos, lambda: tr_n(self._picked_count(), "Add {n} video", "Add {n} videos"))
        self._add_videos.setProperty("role", "primary")
        self._add_videos.setVisible(False)
        self._add_videos.clicked.connect(self._on_add_videos)
        add_row.addWidget(self._add_videos)
        box.addLayout(add_row)

        self._refresh_link_buttons()
        return card

    # ---------- public API ----------

    def set_links_available(self, available: bool) -> None:
        """Whether this machine can take YouTube links (yt-dlp is installed). Shown for Video batches only."""
        self._links_available = available
        self._show_links_if_video()

    def show_link_check(self, check: LinkCheck) -> None:
        self._checking = False
        self._found = list(check.videos)
        self._video_list.blockSignals(True)
        self._video_list.clear()
        for video in self._found:
            item = QListWidgetItem()
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self._video_list.addItem(item)
        self._video_list.blockSignals(False)
        self._retitle_videos()
        self._video_list.setVisible(bool(self._found))
        self._add_videos.setVisible(bool(self._found))

        lines = [f"• {link}: {reason}" for link, reason in check.problems]
        if check.playlist_hints:
            lines.append(tr("• A link to a video inside a playlist adds only that video. To add the whole "
                            "playlist, paste its playlist link."))
        if check.capped:
            lines.append(tr("• Only the first {n} videos were taken: one batch holds at most that many.",
                            n=len(self._found)))
        self._links_problems.setText("\n".join(lines))   # YouTube's own reasons are not translated
        self._links_problems.setVisible(bool(lines))
        if self._found:
            tl.text(self._links_note, lambda: tr_n(len(self._found), "{n} video found.", "{n} videos found."))
        else:
            tl.text(self._links_note, "No videos that can be downloaded were found.")
        self._refresh_link_buttons()

    def show_link_check_failure(self, message: str) -> None:
        self._checking = False
        tl.text(self._links_note, tl.plain(message))   # already in the display language
        self._refresh_link_buttons()

    def set_busy(self, busy: bool) -> None:
        """
        Busy no longer locks the form: a batch started while another runs (or a chat turn is answered) waits its turn
        in the queue. Only the language list is held while a language switch or batch rebuilds the engine.
        """
        self._busy = busy
        self._language.setEnabled(not busy)
        self._refresh_link_buttons()

    def set_languages(self, options: List[LanguageOption], selected: str) -> None:
        self._language.clear()
        for option in options:
            self._language.addItem(option.name, option.code)
        self.select_language(selected)

    def select_language(self, code: str) -> None:
        """Defaults the next batch to `code` (the active language); the user can still pick another."""
        index = self._language.findData(code)
        if index >= 0:
            self._language.setCurrentIndex(index)

    def apply_tick(self, tick: ProgressTick) -> None:
        """Moves the step the tick's job belongs to. A job outside every step is not shown at all."""
        stage = stage_for(tick.phase)
        if stage is None or stage.key not in self._stages.keys:
            return
        self._last_signal_at = time.monotonic()
        tl.text(self._note, tl.plain(""))
        if tick.source_id is not None:
            self._files.add(tick.source_id)

        if tick.state in (JobProgressState.COMPLETED, JobProgressState.FAILED):
            self._done_in_stage[stage.key] = self._done_in_stage.get(stage.key, 0) + 1

        self._stages.advance(stage.key, self._fraction(stage.key))
        self._show_position(stage.key)

    def start_run(self, videos: int = 0, mode: Optional[IngestMode] = None, label: str = "") -> None:
        """
        A batch began running (from the queue). `videos` > 0 for a batch from YouTube links: it downloads that many
        videos first. `mode` is the batch's own kind (the form may already show the next one's).
        """
        if mode is None:
            mode = IngestMode(self._mode.currentData()) if not videos else IngestMode.VIDEO
        self._run_mode = mode
        self._run_label = label
        self._run_videos = videos
        self._files.clear()
        self._done_in_stage.clear()
        self._report.setVisible(False)
        self._stages.set_stages(stages_for(self._run_mode, from_links=bool(videos)))
        self._stages.setVisible(True)
        self._patience.setVisible(True)
        first = DOWNLOADING if videos else PREPARING
        self._stages.advance(first.key, 0.0 if videos else None)
        self._started_at = time.monotonic()
        self._last_signal_at = time.monotonic()
        self._show_position(first.key)
        self._reset_note()
        self._silence_timer.start()

    def show_summary(self, summary: IngestionSummary) -> None:
        self._finish()
        if summary.stopped:
            self._stages.fail()
            tl.text(self._phase_label, "Stopped")
        else:
            self._stages.finish()
            tl.text(self._phase_label, "Finished")
        self._report.apply(summary)
        self._report.setVisible(True)

    def show_failure(self, message: str) -> None:
        self._finish()
        self._stages.fail()
        tl.text(self._phase_label, "Stopped")
        tl.text(self._note, tl.plain(message))   # already in the display language
        self._note.setProperty("role", "banner-danger")
        self._note.style().unpolish(self._note)
        self._note.style().polish(self._note)

    # ---------- internals ----------

    def _finish(self) -> None:
        self._silence_timer.stop()
        self._patience.setVisible(False)

    def _fraction(self, key: str) -> Optional[float]:
        """How far through its step the batch is, estimated from files done; None while the batch size is unknown."""
        if key == DOWNLOADING.key:
            return self._done_in_stage.get(key, 0) / max(1, self._run_videos)
        if key == PREPARING.key or not self._files:
            return None
        expected = len(self._files) * JOBS_PER_STAGE.get((self._run_mode, key), 1)
        return self._done_in_stage.get(key, 0) / expected

    def _show_position(self, key: str) -> None:
        keys = self._stages.keys
        files = len(self._files)
        position = keys.index(key) + 1

        def line() -> str:
            step = tr("Step {current} of {total}", current=position, total=len(keys))
            return f"{step} · {tr_n(files, '{n} file', '{n} files')}" if files else step

        tl.text(self._phase_label, line)

    def _reset_note(self) -> None:
        tl.text(self._note, tl.plain(""))
        self._note.setProperty("role", "subtle")
        self._note.style().unpolish(self._note)
        self._note.style().polish(self._note)

    def _check_silence(self) -> None:
        silent_for = time.monotonic() - self._last_signal_at
        if silent_for < _SILENCE_WARN_SECONDS:
            return
        started = self._started_at or time.monotonic()
        tl.text(self._note, lambda: tr(
            "Still working — {elapsed} so far. The current step is taking a while, which is normal for larger "
            "files.", elapsed=duration(time.monotonic() - started),
        ))

    def _on_browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("Choose a folder to add"))
        if folder:
            self.add_targets([folder])

    def _on_add_files(self) -> None:
        mode = IngestMode(self._mode.currentData())
        suffixes = sorted(self._suffixes.get(mode, ()))
        pattern = " ".join(f"*{suffix}" for suffix in suffixes)
        filters = f"{tr(_MODE_NAMES[mode])} ({pattern});;{tr('All files')} (*)" if pattern else f"{tr('All files')} (*)"
        files, _ = QFileDialog.getOpenFileNames(self, tr("Choose files to add"), "", filters)
        if files:
            self.add_targets(files)

    def _on_add_typed(self) -> None:
        typed = self._path.text().strip()
        if typed:
            self.add_targets([typed])
            self._path.clear()

    # ---------- targets ----------

    def set_accepted_suffixes(self, suffixes: Dict[IngestMode, FrozenSet[str]]) -> None:
        self._suffixes = dict(suffixes)
        self._describe_targets()

    def add_targets(self, paths: List[str]) -> None:
        """Adds files and folders to the next batch, once each; folders are walked when the batch runs."""
        present = set(self.targets())
        for path in paths:
            path = str(path).strip()
            if not path or path in present:
                continue
            present.add(path)
            item = QListWidgetItem(path)
            item.setToolTip(path)
            self._targets.addItem(item)
        self._describe_targets()

    def targets(self) -> List[str]:
        return [self._targets.item(row).text() for row in range(self._targets.count())]

    def _on_remove_targets(self) -> None:
        for item in self._targets.selectedItems():
            self._targets.takeItem(self._targets.row(item))
        self._describe_targets()

    def _on_clear_targets(self) -> None:
        self._targets.clear()
        self._describe_targets()

    def _describe_targets(self) -> None:
        """How many files and folders the next batch holds, and which picked files are not of its kind."""
        targets = self.targets()
        shown = bool(targets)
        self._targets.setVisible(shown)
        self._remove_targets.setVisible(shown)
        self._clear_targets.setVisible(shown)
        if not shown:
            tl.text(self._targets_note, tl.plain(""))
            return
        mode = IngestMode(self._mode.currentData())
        accepted = self._suffixes.get(mode)
        folders = [t for t in targets if Path(t).is_dir()]
        files = [t for t in targets if t not in folders]
        foreign = [t for t in files if accepted and Path(t).suffix.lower() not in accepted]

        def note() -> str:
            bits = []
            if files:
                bits.append(tr_n(len(files), "{n} file", "{n} files"))
            if folders:
                bits.append(tr_n(len(folders), "{n} folder (walked with its subfolders)",
                                 "{n} folders (walked with their subfolders)"))
            line = " · ".join(bits)
            if foreign:
                line += "  —  " + tr_n(len(foreign), "{n} picked file is not of this kind and will not be added.",
                                       "{n} picked files are not of this kind and will not be added.")
            return line

        tl.text(self._targets_note, note)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls() and any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self.add_targets(paths)
            event.acceptProposedAction()

    # ---------- glossary ----------

    def set_glossaries(self, language: str, options: List[GlossaryOption], selected: Optional[str]) -> None:
        self._glossary_language = language
        self._glossary.blockSignals(True)
        self._glossary.clear()
        for option in options:
            self._glossary.addItem(option.name + (f"  ({tr('imported')})" if option.imported else ""), option.key)
        index = self._glossary.findData(selected) if selected else -1
        self._glossary.setCurrentIndex(index if index >= 0 else 0)
        self._glossary.blockSignals(False)
        self._show_glossary_if_spoken()

    def glossary_key_for(self, mode: IngestMode) -> Optional[str]:
        """The glossary picked for a batch of `mode` (the YouTube batch is always Video)."""
        if mode not in _GLOSSARY_MODES or self._glossary.count() == 0:
            return None
        data = self._glossary.currentData()
        return str(data) if data is not None else None

    def glossary_key(self) -> Optional[str]:
        if IngestMode(self._mode.currentData()) not in _GLOSSARY_MODES or self._glossary.count() == 0:
            return None
        data = self._glossary.currentData()
        return str(data) if data is not None else None

    def show_glossary_problem(self, message: str) -> None:
        tl.text(self._note, tl.plain(message))   # already in the display language
        self._note.setProperty("role", "banner-warning")
        self._note.style().unpolish(self._note)
        self._note.style().polish(self._note)

    def _on_glossary_chosen(self, _index: int) -> None:
        key = self.glossary_key()
        if key:
            self.glossaryChosen.emit(str(self._language.currentData()), key)

    def _on_import_glossary(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("Choose a glossary file"), "",
                                              f"{tr('Glossary')} (*.json);;{tr('All files')} (*)")
        if path:
            self.glossaryImportRequested.emit(str(self._language.currentData()), path)

    def _show_glossary_if_spoken(self) -> None:
        spoken = IngestMode(self._mode.currentData()) in _GLOSSARY_MODES
        for widget in (self._glossary_caption, self._glossary, self._import_glossary):
            widget.setVisible(spoken)

    def _on_mode_changed(self, *_args) -> None:
        self._show_glossary_if_spoken()
        self._describe_targets()

    def _on_language_changed(self, *_args) -> None:
        code = self._language.currentData()
        if code is not None:
            self.glossaryOptionsWanted.emit(str(code))

    # ---------- the queue ----------

    def set_queue(self, batches: List[QueuedBatch]) -> None:
        self._queue.set_batches(batches)
        self._queue.setVisible(bool(batches))

    def _on_stop_requested(self, batch_id: int) -> None:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(tr("Stop this batch?"))
        box.setText(tr("The batch stops once the step it is on finishes for the current file, which can take a "
                       "few minutes."))
        box.setInformativeText(tr(
            "A batch works through all its files step by step and indexes them at the end, so every file of this "
            "batch that has not been indexed yet is removed again: before the indexing step, that is the whole "
            "batch. Material from earlier batches is not touched, and you can add the same files again later."))
        keep = box.addButton(tr("Keep running"), QMessageBox.ButtonRole.RejectRole)
        box.addButton(tr("Stop batch"), QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(keep)
        box.exec()
        if box.clickedButton() is not keep:
            self.batchStopRequested.emit(batch_id)

    def _show_links_if_video(self, *_args) -> None:
        self._links.setVisible(self._links_available and IngestMode(self._mode.currentData()) is IngestMode.VIDEO)

    def _typed_links(self) -> List[str]:
        return [line.strip() for line in self._link_text.toPlainText().splitlines() if line.strip()]

    def _picked(self) -> List[YouTubeVideo]:
        return [video for row, video in enumerate(self._found)
                if self._video_list.item(row).checkState() == Qt.CheckState.Checked]

    def _picked_count(self) -> int:
        return len(self._picked()) if self._video_list.count() == len(self._found) else 0

    def _retitle_videos(self) -> None:
        for row, video in enumerate(self._found):
            item = self._video_list.item(row)
            if item is not None:
                item.setText(f"{video.title} · {duration(video.duration)}" if video.duration else video.title)

    def _refresh_link_buttons(self) -> None:
        self._check_links.setEnabled(not self._checking and bool(self._typed_links()))
        self._add_videos.setEnabled(self._picked_count() > 0)
        tl.retranslate_widget(self._add_videos)

    def _on_check_links(self) -> None:
        links = self._typed_links()
        if not links:
            return
        self._checking = True
        tl.text(self._links_note, "Checking the links…")
        self._refresh_link_buttons()
        self.linksCheckRequested.emit(links)

    def _on_add_videos(self) -> None:
        picked = self._picked()
        if picked:
            self.linkIngestRequested.emit(picked, str(self._language.currentData()))

    def _on_start(self) -> None:
        """Queues the listed files and folders (plus a typed path not yet added) as one batch, then clears the list."""
        self._on_add_typed()
        targets = self.targets()
        if not targets:
            tl.text(self._targets_note, "Add at least one file or folder first.")
            return
        # Rebuilt from the combo's QVariant: a str-derived Enum comes back as a plain str, and an
        # `is` comparison in the gateway would then silently run the video pipeline on audio.
        mode = IngestMode(self._mode.currentData())
        label = targets[0] if len(targets) == 1 else tr_n(len(targets), "{n} item", "{n} items")
        self.ingestRequested.emit(IngestBatchSpec(
            targets=tuple(targets), mode=mode, language=str(self._language.currentData()),
            glossary_key=self.glossary_key(), label=label))

    def batch_accepted(self) -> None:
        """The bridge queued the batch: the form is cleared for the next one."""
        self._on_clear_targets()


class _ReportCard(QFrame):
    """How the batch went: how many files, how many made it in, and which did not and why, in plain words."""

    def __init__(self) -> None:
        super().__init__()
        self.setProperty("role", "card")
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(18, 14, 18, 14)
        self._grid.setHorizontalSpacing(32)
        self._grid.setVerticalSpacing(4)

        self._values = {}
        for column, (key, caption_text) in enumerate(
            (("scanned", N_("Files")), ("succeeded", N_("Added")), ("failed", N_("Not added")),
             ("elapsed", N_("Time")))
        ):
            value = QLabel("0")
            value.setProperty("role", "metric")
            caption = tl.label(caption_text, role="subtle")
            self._grid.addWidget(value, 0, column, alignment=Qt.AlignmentFlag.AlignLeft)
            self._grid.addWidget(caption, 1, column, alignment=Qt.AlignmentFlag.AlignLeft)
            self._values[key] = value
        self._grid.setColumnStretch(4, 1)

        self._errors = QLabel("")
        self._errors.setWordWrap(True)
        self._errors.setVisible(False)
        self._grid.addWidget(self._errors, 2, 0, 1, 5)

        self._notes = QLabel("")
        self._notes.setWordWrap(True)
        self._notes.setProperty("role", "subtle")
        self._notes.setVisible(False)
        self._grid.addWidget(self._notes, 3, 0, 1, 5)

    def apply(self, summary: IngestionSummary) -> None:
        self._values["scanned"].setText(str(summary.files))
        self._values["succeeded"].setText(str(summary.succeeded))
        self._values["failed"].setText(str(summary.failed))
        tl.text(self._values["elapsed"], lambda: duration(summary.duration_seconds))

        if summary.errors:
            tl.text(self._errors, lambda: "\n".join(
                f"• {file_label(key)}: {file_problem(message)}" for key, message in summary.errors))
            self._errors.setProperty("role", "banner-warning")
            self._errors.setVisible(True)
        else:
            self._errors.setVisible(False)

        def notes() -> str:
            lines = []
            if summary.stopped:
                lines.append(tr_n(summary.removed, "Stopped. {n} file that had not been indexed was removed again.",
                                  "Stopped. {n} files that had not been indexed were removed again."))
            if summary.skipped_by_kind:
                kinds = ", ".join(f"{count} {tr(_KIND_NAMES.get(kind, _KIND_NAMES['other']))}"
                                  for kind, count in summary.skipped_by_kind)
                lines.append(tr("Left out as another kind (add them in their own batch): {kinds}", kinds=kinds))
            return "\n".join(lines)

        tl.text(self._notes, notes)
        self._notes.setVisible(bool(summary.stopped or summary.skipped_by_kind))


class _QueuePanel(QFrame):
    """The batches: what runs, what waits (with its place in line), and how each finished batch went."""

    cancelRequested = Signal(int)
    stopRequested = Signal(int)
    dismissRequested = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setProperty("role", "card")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(18, 12, 18, 12)
        self._layout.setSpacing(6)
        self._layout.addWidget(tl.label("Batches", role="subtle"))
        self._rows = QVBoxLayout()
        self._rows.setSpacing(4)
        self._layout.addLayout(self._rows)
        self._batches: List[QueuedBatch] = []
        tl.on_retranslate(self, "rows", self._render)

    def set_batches(self, batches: List[QueuedBatch]) -> None:
        self._batches = list(batches)
        self._render()

    def _render(self) -> None:
        while self._rows.count():
            item = self._rows.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        for batch in self._batches:
            self._rows.addWidget(self._row(batch))

    def _row(self, batch: QueuedBatch) -> QWidget:
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(8)
        spec = batch.spec
        name = spec.label or (spec.targets[0] if spec.targets else tr("YouTube videos"))
        what = QLabel(f"{tr(_MODE_NAMES[spec.mode])} · {spec.language.upper()} · {Path(name).name or name}")
        what.setToolTip("\n".join(spec.targets))
        line.addWidget(what, stretch=1)

        status = tr(_BATCH_STATUS[batch.status])
        if batch.status is BatchStatus.WAITING and batch.position:
            status = tr("Waiting · {position} in line", position=batch.position)
        elif batch.summary is not None and batch.status in (BatchStatus.DONE, BatchStatus.STOPPED):
            status += " · " + tr("{added} of {files} added", added=batch.summary.succeeded, files=batch.summary.files)
        elif batch.status is BatchStatus.FAILED and batch.error:
            status += " · " + batch.error
        state = QLabel(status)
        state.setProperty("role", "subtle")
        state.setWordWrap(True)
        line.addWidget(state, stretch=1)

        if batch.status is BatchStatus.WAITING:
            button = QPushButton(tr("Cancel"))
            button.clicked.connect(lambda _=False, b=batch.batch_id: self.cancelRequested.emit(b))
            line.addWidget(button)
        elif batch.status is BatchStatus.RUNNING:
            button = QPushButton(tr("Stop"))
            button.clicked.connect(lambda _=False, b=batch.batch_id: self.stopRequested.emit(b))
            line.addWidget(button)
        elif batch.status.is_finished:
            button = QPushButton("✕")
            button.setToolTip(tr("Clear from the list"))
            button.setFixedWidth(32)
            button.clicked.connect(lambda _=False, b=batch.batch_id: self.dismissRequested.emit(b))
            line.addWidget(button)
        return row
