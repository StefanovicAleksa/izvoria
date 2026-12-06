# Path: app/features/source_removal/domain/interfaces.py

from abc import ABC, abstractmethod
from datetime import datetime
from typing import List, Sequence


class ISourceRemovalRepository(ABC):
    """Rows of sources and everything ingestion made from them."""

    @abstractmethod
    def existing(self, source_ids: Sequence[str]) -> List[str]:
        """The given ids that name a source."""

    @abstractmethod
    def unfinished_since(self, since: datetime) -> List[str]:
        """Sources created at or after `since` that have no indexed chunk."""

    @abstractmethod
    def remove(self, source_ids: Sequence[str]) -> List[str]:
        """Deletes the sources and every row made from them in one transaction; returns their vault file paths."""
