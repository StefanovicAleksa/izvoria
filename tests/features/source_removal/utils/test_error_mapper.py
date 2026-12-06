# Path: tests/features/source_removal/utils/test_error_mapper.py

import pytest

from app.core.database import exceptions as db_exc
from app.features.source_removal import exceptions as exc
from app.features.source_removal.utils.error_mapper import map_source_removal_error


class TestMapSourceRemovalError:
    @pytest.mark.parametrize("raised, expected", [
        (ValueError("bad id"), exc.SourceRemovalDataError),
        (db_exc.DataError("bad"), exc.SourceRemovalDataError),
        (db_exc.IntegrityError("fk"), exc.SourceRemovalDataError),
        (db_exc.DatabaseError("down"), exc.SourceRemovalSystemError),
        (RuntimeError("odd"), exc.SourceRemovalError),
    ])
    def test_translates(self, raised, expected):
        mapped = map_source_removal_error(raised, context="ctx")
        assert type(mapped) is expected
        assert mapped.original_exception is raised

    def test_feature_errors_pass_through(self):
        error = exc.SourceNotFoundError("gone")
        assert map_source_removal_error(error) is error
