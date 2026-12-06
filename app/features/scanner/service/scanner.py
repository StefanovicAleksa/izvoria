import os
from pathlib import Path
from typing import Generator, Iterable, Union

from app.features.scanner.domain.interfaces import IScanner
from app.features.scanner.domain.entities import ScannedFile
import logging

from app.features.scanner.utils.filters import is_extension_allowed, is_directory_ignored, is_onyx_output
from app.features.scanner.utils.error_mapper import map_scanner_error
from app.features.scanner import exceptions as exc

logger = logging.getLogger(__name__)


class FileScanner(IScanner):
    def scan(self, root_path: str | Path) -> Generator[ScannedFile, None, None]:
        """
        Recursively scans the directory.
        Delegates error mapping to 'utils.error_mapper'.
        """
        target_path = Path(root_path).resolve()

        # Guard Clause: Fail fast if root doesn't exist
        if not target_path.exists():
            raise exc.ScanPathNotFound(f"Root directory not found: {target_path}")

        # A batch of one file arrives here as a plain path (ScanPhase sends a str to scan(), a list to
        # scan_paths()); os.walk on a file raises NotADirectoryError through onerror.
        if not target_path.is_dir():
            yield from self._single_file(target_path)
            return

        # Helper to force os.walk to raise errors immediately
        def _raise_error(e: OSError):
            raise e

        if is_onyx_output(target_path):
            logger.warning(f"{target_path} holds Izvoria's own output (vault or reports); nothing is ingested from it.")
            return

        try:
            # FIX: Added 'onerror=_raise_error'
            # Without this, os.walk silently skips locked directories.
            for root, dirs, files in os.walk(target_path, onerror=_raise_error):

                # 1. Filter Directories (In-place modification)
                dirs[:] = [d for d in dirs
                           if not is_directory_ignored(d) and not is_onyx_output(Path(root) / d)]

                for file in files:
                    file_path = Path(root) / file

                    # 2. Filter Files
                    if not is_extension_allowed(file_path):
                        continue

                    # 3. Yield Result
                    try:
                        stat = file_path.stat()

                        yield ScannedFile(
                            path=file_path,
                            file_name=file_path.name,
                            extension=file_path.suffix.lower(),
                            size_bytes=stat.st_size
                        )
                    except OSError:
                        # Strategy: Skip individual unreadable files, don't crash the whole scan.
                        continue

        except Exception as e:
            # Now this block will actually catch the PermissionError raised by _raise_error
            raise map_scanner_error(e, context=str(target_path)) from e

    def scan_paths(self, paths: Iterable[Union[str, Path]]) -> Generator[ScannedFile, None, None]:
        """
        Scans a mix of files and folders: a folder is walked as scan() walks it, a file is taken when its
        extension is supported and it is not Izvoria's own output. A file reached twice (listed, and inside a
        listed folder) is yielded once. A path that does not exist fails the scan, like a missing root.
        """
        seen = set()
        for raw in paths:
            target = Path(raw).resolve()
            if target.is_dir():
                found = self.scan(target)
            elif target.is_file():
                found = self._single_file(target)
            else:
                raise exc.ScanPathNotFound(f"Path not found: {target}")
            for scanned in found:
                key = str(Path(scanned.path).resolve())
                if key not in seen:
                    seen.add(key)
                    yield scanned

    @staticmethod
    def _single_file(file_path: Path) -> Generator[ScannedFile, None, None]:
        if not is_extension_allowed(file_path) or is_onyx_output(file_path.parent):
            return
        try:
            stat = file_path.stat()
        except OSError:
            return
        yield ScannedFile(path=file_path, file_name=file_path.name, extension=file_path.suffix.lower(),
                          size_bytes=stat.st_size)
