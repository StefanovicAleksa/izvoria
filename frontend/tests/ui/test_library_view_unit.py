# Path: frontend/tests/ui/test_library_view_unit.py

"""The Library: lists files by title, filters, edits a title and topic, and deletes only after confirming."""

import uuid

import pytest

pytest.importorskip("PySide6")

from izvoria_desktop.domain.entities import LibrarySource  # noqa: E402
from izvoria_desktop.ui.views.library_view import LibraryView  # noqa: E402

ITEMS = [
    LibrarySource(uuid.uuid4(), "day1.mp4", "video", "en", title="Trading Decoded, Day 1", topic="Futures basics"),
    LibrarySource(uuid.uuid4(), "overview.pdf", "document", "en"),
]


@pytest.fixture
def view(qt_app):
    instance = LibraryView()
    instance.set_items(ITEMS)
    yield instance
    instance.deleteLater()


def test_files_are_listed_by_title_or_else_their_name(view):
    titles = [view._table.item(row, 0).text() for row in range(view._table.rowCount())]
    assert titles == ["Trading Decoded, Day 1", "overview.pdf"]
    assert view._count.text() == "2 files"


def test_the_filter_matches_name_title_and_topic(view):
    view._filter.setText("futures")
    assert view._table.rowCount() == 1


def test_nothing_selected_means_nothing_to_edit_or_delete(view):
    assert not view._edit.isEnabled() and not view._delete.isEnabled()
    view._table.selectRow(0)
    assert view._edit.isEnabled() and view._delete.isEnabled()
    view.set_busy(True)
    assert not view._delete.isEnabled()


def test_a_saved_title_shows_at_once_and_a_deleted_file_goes(view):
    from izvoria_desktop.domain.entities import LibrarySource
    view.apply_saved(LibrarySource(ITEMS[1].source_id, "", "", title="Course overview", topic="Calendar"))
    assert view._table.item(1, 0).text() == "Course overview"

    view.remove(ITEMS[0].source_id)
    assert view._table.rowCount() == 1
