# Path: tests/features/source_removal/data/test_source_removal_repository.py

from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest

from app.core.database import exceptions as db_exc
from app.features.source_removal.data.source_removal_repository import PostgresSourceRemovalRepository
from app.features.source_removal.exceptions import SourceRemovalSystemError
from app.features.source_removal.utils import removal_sql as sql


class TestPostgresSourceRemovalRepository:
    @pytest.fixture
    def connection(self):
        return MagicMock()

    @pytest.fixture
    def db(self, connection):
        session = MagicMock()
        session.connection.return_value = connection
        db = MagicMock()

        @contextmanager
        def scope():
            yield session
        db.session.side_effect = scope
        return db

    def test_remove_deletes_jobs_then_sources_then_files_and_returns_paths(self, db, connection):
        connection.exec_driver_sql.return_value.fetchall.return_value = [("f1", "/v/a.mp4"), ("f2", "/v/a.wav")]

        paths = PostgresSourceRemovalRepository(db).remove(["s1"])

        statements = [c.args[0] for c in connection.exec_driver_sql.call_args_list]
        assert statements == [sql.SOURCE_FILES_SQL, sql.DELETE_JOBS_SQL, sql.DELETE_SOURCES_SQL, sql.DELETE_FILES_SQL]
        assert connection.exec_driver_sql.call_args_list[3].args[1] == {"file_ids": ["f1", "f2"]}
        assert paths == ["/v/a.mp4", "/v/a.wav"]

    def test_remove_without_files_skips_the_files_delete(self, db, connection):
        connection.exec_driver_sql.return_value.fetchall.return_value = []
        PostgresSourceRemovalRepository(db).remove(["s1"])
        assert sql.DELETE_FILES_SQL not in [c.args[0] for c in connection.exec_driver_sql.call_args_list]

    def test_remove_of_nothing_touches_nothing(self, db, connection):
        assert PostgresSourceRemovalRepository(db).remove([]) == []
        connection.exec_driver_sql.assert_not_called()

    def test_unfinished_since_passes_the_start_time(self, db, connection):
        connection.exec_driver_sql.return_value.fetchall.return_value = [("s9",)]
        assert PostgresSourceRemovalRepository(db).unfinished_since("t0") == ["s9"]
        assert connection.exec_driver_sql.call_args.args == (sql.UNFINISHED_SOURCES_SQL, {"since": "t0"})

    def test_a_database_failure_is_translated(self, db, connection):
        connection.exec_driver_sql.side_effect = db_exc.DatabaseError("down")
        with pytest.raises(SourceRemovalSystemError):
            PostgresSourceRemovalRepository(db).existing(["s1"])
