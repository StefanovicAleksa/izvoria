# Path: app/features/source_removal/service/source_removal_api.py

import logging
from datetime import datetime
from pathlib import Path
from typing import Iterable, Union

from app.features.source_removal.domain.entities import SourceRemovalReport
from app.features.source_removal.domain.interfaces import ISourceRemovalRepository
from app.features.source_removal.exceptions import SourceNotFoundError
from app.features.source_removal.utils.error_mapper import map_source_removal_error
from app.features.source_removal.utils.removal_sql import normalize_ids, unlink_inside

logger = logging.getLogger(__name__)


class SourceRemovalAPI:
    """
    Removes ingested files from the index with everything ingestion made from them: rows first (one transaction),
    then the vault files, so a failure never leaves rows pointing at deleted files.
    """

    def __init__(self, repository: ISourceRemovalRepository, vault_root: Union[str, Path]):
        self._repo = repository
        self._vault_root = Path(vault_root)

    def remove(self, source_ids: Iterable) -> SourceRemovalReport:
        """Removes the given sources. Raises SourceNotFoundError when none of them exists."""
        try:
            ids = normalize_ids(source_ids)
        except Exception as e:
            raise map_source_removal_error(e, context="Parsing source ids") from e
        existing = self._repo.existing(ids)
        if not existing:
            raise SourceNotFoundError(f"No source with id {', '.join(ids) or '(none)'} exists.")
        return self._remove(existing)

    def remove_unfinished(self, since: datetime) -> SourceRemovalReport:
        """Removes sources created since `since` that never reached the index (a stopped batch's)."""
        ids = self._repo.unfinished_since(since)
        if not ids:
            return SourceRemovalReport()
        report = self._remove(ids)
        logger.info(f"Removed {report.count} unfinished source(s) and {report.files_removed} vault file(s).")
        return report

    def _remove(self, ids) -> SourceRemovalReport:
        paths = self._repo.remove(ids)
        removed = unlink_inside(paths, self._vault_root)
        return SourceRemovalReport(source_ids=list(ids), files_removed=removed)
