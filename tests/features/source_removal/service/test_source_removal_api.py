# Path: tests/features/source_removal/service/test_source_removal_api.py

import uuid
from datetime import datetime, timezone
from unittest.mock import Mock, patch

import pytest

from app.features.source_removal.exceptions import SourceNotFoundError, SourceRemovalDataError
from app.features.source_removal.service.source_removal_api import SourceRemovalAPI


class TestSourceRemovalAPI:
    @pytest.fixture
    def repo(self):
        return Mock()

    @pytest.fixture
    def api(self, repo, tmp_path):
        return SourceRemovalAPI(repo, vault_root=tmp_path)

    def test_removes_rows_then_unlinks_their_vault_files(self, api, repo, tmp_path):
        source_id = str(uuid.uuid4())
        repo.existing.return_value = [source_id]
        repo.remove.return_value = ["/vault/a.mp4"]

        with patch("app.features.source_removal.service.source_removal_api.unlink_inside", return_value=1) as unlink:
            report = api.remove([uuid.UUID(source_id)])

        repo.remove.assert_called_once_with([source_id])
        unlink.assert_called_once_with(["/vault/a.mp4"], tmp_path)
        assert report.source_ids == [source_id] and report.files_removed == 1 and report.count == 1

    def test_an_unknown_source_raises_not_found(self, api, repo):
        repo.existing.return_value = []
        with pytest.raises(SourceNotFoundError):
            api.remove([uuid.uuid4()])
        repo.remove.assert_not_called()

    def test_a_malformed_id_raises_a_data_error(self, api, repo):
        with pytest.raises(SourceRemovalDataError):
            api.remove(["nope"])

    def test_remove_unfinished_with_nothing_unfinished(self, api, repo):
        repo.unfinished_since.return_value = []
        assert api.remove_unfinished(datetime.now(timezone.utc)).count == 0
        repo.remove.assert_not_called()

    def test_remove_unfinished_removes_them(self, api, repo):
        since = datetime.now(timezone.utc)
        repo.unfinished_since.return_value = ["s1", "s2"]
        repo.remove.return_value = []

        report = api.remove_unfinished(since)

        repo.unfinished_since.assert_called_once_with(since)
        repo.remove.assert_called_once_with(["s1", "s2"])
        assert report.count == 2
