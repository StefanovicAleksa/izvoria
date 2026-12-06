# Path: app/features/source_removal/domain/entities.py

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class SourceRemovalReport:
    """What a removal did: the sources whose rows are gone, and how many vault files were unlinked."""
    source_ids: List[str] = field(default_factory=list)
    files_removed: int = 0

    @property
    def count(self) -> int:
        return len(self.source_ids)
