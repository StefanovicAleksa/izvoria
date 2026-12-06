from abc import ABC, abstractmethod
from typing import Generator, Iterable, Union
from pathlib import Path
from app.features.scanner.domain.entities import ScannedFile

class IScanner(ABC):
    @abstractmethod
    def scan(self, root_path: str | Path) -> Generator[ScannedFile, None, None]:
        pass

    @abstractmethod
    def scan_paths(self, paths: Iterable[Union[str, Path]]) -> Generator[ScannedFile, None, None]:
        """A mix of files and folders: folders are walked, files taken as they are."""
        pass
