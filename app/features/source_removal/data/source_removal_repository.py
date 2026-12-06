# Path: app/features/source_removal/data/source_removal_repository.py

from datetime import datetime
from typing import List, Sequence

from app.core.database.domain.interfaces import IDatabaseManager
from app.features.source_removal.domain.interfaces import ISourceRemovalRepository
from app.features.source_removal.utils import removal_sql as sql
from app.features.source_removal.utils.error_mapper import map_source_removal_error


class PostgresSourceRemovalRepository(ISourceRemovalRepository):
    """Runs the shared removal SQL (psycopg2 placeholders) through SQLAlchemy's driver-level execution."""

    def __init__(self, database: IDatabaseManager):
        self._db = database

    def existing(self, source_ids: Sequence[str]) -> List[str]:
        if not source_ids:
            return []
        try:
            with self._db.session() as session:
                rows = session.connection().exec_driver_sql(
                    sql.EXISTING_SOURCES_SQL, {"source_ids": list(source_ids)}).fetchall()
                return [str(row[0]) for row in rows]
        except Exception as e:
            raise map_source_removal_error(e, context="Looking up sources to remove") from e

    def unfinished_since(self, since: datetime) -> List[str]:
        try:
            with self._db.session() as session:
                rows = session.connection().exec_driver_sql(sql.UNFINISHED_SOURCES_SQL, {"since": since}).fetchall()
                return [str(row[0]) for row in rows]
        except Exception as e:
            raise map_source_removal_error(e, context="Finding unfinished sources") from e

    def remove(self, source_ids: Sequence[str]) -> List[str]:
        if not source_ids:
            return []
        ids = list(source_ids)
        try:
            # One session = one transaction: the session scope commits on success and rolls back on any error
            with self._db.session() as session:
                connection = session.connection()
                files = connection.exec_driver_sql(sql.SOURCE_FILES_SQL, {"source_ids": ids}).fetchall()
                file_ids = [str(row[0]) for row in files]
                connection.exec_driver_sql(sql.DELETE_JOBS_SQL, {"source_ids": ids})
                connection.exec_driver_sql(sql.DELETE_SOURCES_SQL, {"source_ids": ids})
                if file_ids:
                    connection.exec_driver_sql(sql.DELETE_FILES_SQL, {"file_ids": file_ids})
            return [row[1] for row in files]
        except Exception as e:
            raise map_source_removal_error(e, context=f"Removing {len(ids)} source(s)") from e
