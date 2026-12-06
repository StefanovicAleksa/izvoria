import pytest
from unittest.mock import patch
from pathlib import Path
from app.features.scanner.service.scanner import FileScanner
from app.features.scanner import exceptions as exc


class TestFileScannerService:

    @pytest.fixture
    def scanner(self):
        return FileScanner()

    def test_scan_root_not_found(self, scanner):
        """Scenario: User provides a path that does not exist."""
        # We mock Path.exists specifically, NOT the Path class itself
        with patch("pathlib.Path.exists", return_value=False):
            with pytest.raises(exc.ScanPathNotFound):
                list(scanner.scan("/ghost/dir"))

    def test_scan_happy_path(self, scanner):
        """
        Scenario:
        - Root exists.
        - Contains 1 valid file (video.mp4).
        - Contains 1 invalid file (script.py).
        """
        # 1. Mock the File System Checks (exists, is_dir, stat)
        # We let the Service create REAL Path objects, but we intercept the disk calls.
        with patch("pathlib.Path.exists", return_value=True), \
                patch("pathlib.Path.is_dir", return_value=True), \
                patch("pathlib.Path.stat") as mock_stat:
            # Configure stat to return a fake size
            mock_stat.return_value.st_size = 1024 * 1024  # 1MB

            # 2. Mock os.walk
            # os.walk yields tuples: (root, dirs, files)
            # We simulate one folder with two files
            mock_walk_data = [
                ("/root", [], ["video.mp4", "script.py"])
            ]

            with patch("app.features.scanner.service.scanner.os.walk", return_value=mock_walk_data):
                # 3. Execute
                results = list(scanner.scan("/root"))

                # 4. Assertions
                assert len(results) == 1

                # Verify the properties
                result_file = results[0]
                assert result_file.file_name == "video.mp4"
                assert result_file.extension == ".mp4"
                assert result_file.size_bytes == 1048576

                # Verify Pydantic accepted the path (It should be a real Path object now)
                assert isinstance(result_file.path, Path)
                # Note: On Windows this might normalize differently, but for unit tests strings match usually
                assert str(result_file.path).endswith("video.mp4")

    def test_scan_skips_ignored_directories(self, scanner):
        """
        Scenario: Ensure the scanner modifies the 'dirs' list in-place
        to prevent recursing into .git or __pycache__.
        """
        with patch("pathlib.Path.exists", return_value=True), \
                patch("pathlib.Path.is_dir", return_value=True):
            # Data: Root contains a "good_dir" and a ".git" dir
            # NOTE: We must provide a real list object that can be modified in-place
            dirs_list = ["good_dir", ".git"]
            mock_walk_data = [
                ("/root", dirs_list, [])
            ]

            with patch("app.features.scanner.service.scanner.os.walk", return_value=mock_walk_data):
                list(scanner.scan("/root"))

                # Assert that ".git" was removed from the list in-place
                assert ".git" not in dirs_list
                assert "good_dir" in dirs_list

    def test_scan_permission_error_during_walk(self, scanner):
        """Scenario: os.walk raises PermissionError (e.g., trying to read /root/secret)."""
        with patch("pathlib.Path.exists", return_value=True), \
                patch("pathlib.Path.is_dir", return_value=True):
            # Mock os.walk to crash
            with patch("app.features.scanner.service.scanner.os.walk", side_effect=PermissionError("Boom")):
                # Expect the Mapper to catch it and raise ScanPermissionError
                with pytest.raises(exc.ScanPermissionError):
                    list(scanner.scan("/root"))

class TestScannerSkipsIzvoriaOutput:
    def test_vault_shards_and_reports_are_not_walked_into(self, tmp_path, monkeypatch):
        from app.core.config import settings
        storage = tmp_path / "onyx_data"
        reports = storage / "development" / "reports"
        monkeypatch.setenv("ONYX_STORAGE_PATH", str(storage))
        monkeypatch.setattr(type(settings), "REPORTS_DIR", property(lambda self: reports))
        for path in (storage / "2026" / "09" / "15" / "frame.jpg", reports / "report.md",
                     storage / "benchmarks" / "sr" / "media" / "talk.wav", tmp_path / "client" / "photo.jpg"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")

        found = {f.file_name for f in FileScanner().scan(tmp_path)}

        assert found == {"talk.wav", "photo.jpg"}

    def test_pointing_straight_at_the_vault_yields_nothing(self, tmp_path, monkeypatch):
        storage = tmp_path / "onyx_data"
        (storage / "2026" / "09").mkdir(parents=True)
        (storage / "2026" / "09" / "clip.mp4").write_bytes(b"x")
        monkeypatch.setenv("ONYX_STORAGE_PATH", str(storage))

        assert list(FileScanner().scan(storage / "2026")) == []


class TestScanPaths:
    """A mix of files and folders, as a desktop drop or file pick gives it."""

    @pytest.fixture
    def scanner(self):
        return FileScanner()

    def test_files_and_folders_mixed_without_duplicates(self, scanner, tmp_path):
        folder = tmp_path / "course" / "day1"
        folder.mkdir(parents=True)
        (folder / "s1.mp4").write_bytes(b"v")
        (folder / "notes.pdf").write_bytes(b"d")
        (folder / "script.py").write_bytes(b"x")
        single = tmp_path / "extra.mp4"
        single.write_bytes(b"v")

        found = sorted(f.file_name for f in scanner.scan_paths([str(tmp_path / "course"), str(single),
                                                                 str(folder / "s1.mp4")]))

        assert found == ["extra.mp4", "notes.pdf", "s1.mp4"]

    def test_an_unsupported_file_is_left_out(self, scanner, tmp_path):
        script = tmp_path / "run.py"
        script.write_bytes(b"x")
        assert list(scanner.scan_paths([str(script)])) == []

    def test_scan_given_one_file_yields_that_file(self, scanner, tmp_path):
        """A one-file desktop batch reaches scan() as a single path, not a folder."""
        book = tmp_path / "Mind Over Markets.pdf"
        book.write_bytes(b"%PDF")

        found = list(scanner.scan(str(book)))

        assert [(f.file_name, f.extension, f.size_bytes) for f in found] == [("Mind Over Markets.pdf", ".pdf", 4)]
        assert found[0].path == book.resolve()

    def test_scan_given_one_unsupported_file_yields_nothing(self, scanner, tmp_path):
        script = tmp_path / "run.py"
        script.write_bytes(b"x")
        assert list(scanner.scan(str(script))) == []

    def test_a_missing_path_fails_the_scan(self, scanner, tmp_path):
        with pytest.raises(exc.ScanPathNotFound):
            list(scanner.scan_paths([str(tmp_path / "ghost.mp4")]))
