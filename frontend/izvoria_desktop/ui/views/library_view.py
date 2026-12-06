# Path: frontend/izvoria_desktop/ui/views/library_view.py

"""
Library: every file the appliance holds, the title and topic it is cited by, and a way to take one out again.

The title and topic are what answers and reports call a file and what the retriever matches a "which file is about…"
question against; the web version lets an administrator correct them, and so does this view. Saving re-embeds the
file's source line (the embedder only, seconds), so it goes through the worker like any model work; listing is a
database read on the reader thread, so it works while a batch is running.

Delete removes the file and everything made from it (transcript, clips, index entries). It is refused while a batch
is ingesting, and confirmed first, because nothing brings it back but adding the file again.
"""

import uuid
from dataclasses import replace
from typing import List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from izvoria_desktop.domain.entities import LibrarySource
from izvoria_desktop.ui import translate as tl
from izvoria_desktop.utils.formatting import when
from izvoria_desktop.utils.i18n import N_, tr, tr_n

_KINDS = {"video": N_("Video"), "audio": N_("Audio"), "document": N_("Document"), "image": N_("Image")}
MAX_TITLE_CHARS = 200
MAX_TOPIC_CHARS = 600


class LibraryView(QWidget):
    refreshRequested = Signal()
    profileEditRequested = Signal(object, str, str)   # source_id, title, topic
    deleteRequested = Signal(object)                  # source_id

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._items: List[LibrarySource] = []
        self._shown: List[LibrarySource] = []
        self._busy = False
        self._build()

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)

        layout.addWidget(tl.label("Library", role="heading"))
        blurb = tl.label("Every file the appliance holds. The title and topic are what answers and reports call a "
                         "file and what a question about a file is matched against; correct them here.", role="subtle")
        blurb.setWordWrap(True)
        layout.addWidget(blurb)

        tools = QHBoxLayout()
        self._filter = QLineEdit()
        tl.placeholder(self._filter, "Filter by name, title or topic…")
        self._filter.textChanged.connect(self._render)
        tools.addWidget(self._filter, stretch=1)
        refresh = QPushButton()
        tl.text(refresh, "Refresh")
        refresh.clicked.connect(self.refreshRequested)
        tools.addWidget(refresh)
        layout.addLayout(tools)

        self._table = QTableWidget(0, 5)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for column in (2, 3, 4):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        tl.on_retranslate(self, "headers", lambda: self._table.setHorizontalHeaderLabels(
            [tr("Title"), tr("Topic"), tr("Kind"), tr("Language"), tr("Added")]))
        self._table.itemSelectionChanged.connect(self._sync_buttons)
        self._table.itemDoubleClicked.connect(lambda _item: self._on_edit())
        layout.addWidget(self._table, stretch=1)

        actions = QHBoxLayout()
        self._count = QLabel("")
        self._count.setProperty("role", "subtle")
        actions.addWidget(self._count, stretch=1)
        self._edit = QPushButton()
        tl.text(self._edit, "Edit title and topic…")
        self._edit.clicked.connect(self._on_edit)
        actions.addWidget(self._edit)
        self._delete = QPushButton()
        tl.text(self._delete, "Delete…")
        self._delete.setProperty("role", "danger")
        self._delete.clicked.connect(self._on_delete)
        actions.addWidget(self._delete)
        layout.addLayout(actions)

        self._note = QLabel("")
        self._note.setWordWrap(True)
        self._note.setVisible(False)
        layout.addWidget(self._note)
        self._sync_buttons()

    # ---------- public API ----------

    def set_items(self, items: List[LibrarySource]) -> None:
        self._items = list(items)
        self._note.setVisible(False)
        tl.on_retranslate(self, "rows", self._render)

    def set_unavailable(self, text: str) -> None:
        self._items = []
        self._render()
        self._show_note(text, "banner-warning")

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._sync_buttons()

    def apply_saved(self, saved: LibrarySource) -> None:
        """The title and topic were saved: the row shows them without waiting for a fresh list."""
        self._items = [
            item if item.source_id != saved.source_id else
            replace(item, title=saved.title, topic=saved.topic)
            for item in self._items
        ]
        self._render()
        self._show_note(tr("Saved."), "subtle")

    def remove(self, source_id: uuid.UUID) -> None:
        self._items = [item for item in self._items if item.source_id != source_id]
        self._render()
        self._show_note(tr("Deleted."), "subtle")

    def show_failure(self, message: str) -> None:
        self._show_note(message, "banner-danger")

    # ---------- internals ----------

    def _render(self) -> None:
        needle = self._filter.text().strip().casefold()
        self._shown = [item for item in self._items if not needle or needle in
                       f"{item.name} {item.title} {item.topic}".casefold()]
        self._table.setRowCount(len(self._shown))
        for row, item in enumerate(self._shown):
            title = QTableWidgetItem(item.display_title)
            title.setToolTip(item.name)
            self._table.setItem(row, 0, title)
            topic = QTableWidgetItem(item.topic)
            topic.setToolTip(item.topic)
            self._table.setItem(row, 1, topic)
            self._table.setItem(row, 2, QTableWidgetItem(tr(_KINDS.get(item.source_type, item.source_type))
                                                         if item.source_type in _KINDS else item.source_type))
            self._table.setItem(row, 3, QTableWidgetItem((item.language or "").upper()))
            self._table.setItem(row, 4, QTableWidgetItem(when(item.created_at) if item.created_at else ""))
        tl.text(self._count, lambda: tr_n(len(self._items), "{n} file", "{n} files"))
        self._sync_buttons()

    def _selected(self) -> Optional[LibrarySource]:
        rows = self._table.selectionModel().selectedRows() if self._table.selectionModel() else []
        if not rows:
            return None
        row = rows[0].row()
        return self._shown[row] if 0 <= row < len(self._shown) else None

    def _sync_buttons(self) -> None:
        chosen = self._selected() is not None
        self._edit.setEnabled(chosen and not self._busy)
        self._delete.setEnabled(chosen and not self._busy)

    def _show_note(self, text: str, role: str) -> None:
        tl.text(self._note, tl.plain(text))
        self._note.setProperty("role", role)
        self._note.style().unpolish(self._note)
        self._note.style().polish(self._note)
        self._note.setVisible(bool(text))

    def _on_edit(self) -> None:
        item = self._selected()
        if item is None or self._busy:
            return
        dialog = _ProfileDialog(item, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            title, topic = dialog.values()
            if title:
                self.profileEditRequested.emit(item.source_id, title, topic)

    def _on_delete(self) -> None:
        item = self._selected()
        if item is None or self._busy:
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(tr("Delete this file?"))
        box.setText(tr("“{name}” and everything made from it (transcript, clips, index entries) will be removed.",
                       name=item.display_title))
        box.setInformativeText(tr("Answers and reports can no longer cite it. Only adding the file again brings "
                                  "it back."))
        keep = box.addButton(tr("Keep"), QMessageBox.ButtonRole.RejectRole)
        box.addButton(tr("Delete"), QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(keep)
        box.exec()
        if box.clickedButton() is not keep:
            self.deleteRequested.emit(item.source_id)


class _ProfileDialog(QDialog):
    def __init__(self, item: LibrarySource, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle(tr("Title and topic"))
        self.setMinimumWidth(520)
        form = QFormLayout(self)
        name = QLabel(item.name)
        name.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow(tr("File"), name)
        self._title = QLineEdit(item.title or item.name)
        self._title.setMaxLength(MAX_TITLE_CHARS)
        form.addRow(tr("Title"), self._title)
        self._topic = QPlainTextEdit(item.topic)
        self._topic.setMaximumHeight(110)
        form.addRow(tr("Topic"), self._topic)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def values(self) -> tuple:
        title = " ".join(self._title.text().split())[:MAX_TITLE_CHARS]
        topic = " ".join(self._topic.toPlainText().split())[:MAX_TOPIC_CHARS]
        return title, topic
