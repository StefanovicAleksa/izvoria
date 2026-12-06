# Path: tests/features/source_removal/utils/test_removal_sql.py

import ast
from pathlib import Path

import pytest

from app.features.source_removal.utils import removal_sql
from app.features.source_removal.utils.removal_sql import normalize_ids, unlink_inside


class TestUnlinkInside:
    def test_removes_vault_files_and_the_folders_left_empty(self, tmp_path):
        vault = tmp_path / "vault"
        shard = vault / "2026" / "12" / "05"
        shard.mkdir(parents=True)
        (shard / "a.mp4").write_bytes(b"x")
        (shard / "a.wav").write_bytes(b"x")

        removed = unlink_inside([str(shard / "a.mp4"), str(shard / "a.wav")], vault)

        assert removed == 2
        assert not (vault / "2026").exists() and vault.exists()

    def test_never_touches_a_file_outside_the_vault(self, tmp_path):
        vault = tmp_path / "vault"
        vault.mkdir()
        outside = tmp_path / "client.mp4"
        outside.write_bytes(b"x")

        assert unlink_inside([str(outside)], vault) == 0
        assert outside.exists()

    def test_never_follows_a_symlink(self, tmp_path):
        vault = tmp_path / "vault"
        vault.mkdir()
        target = tmp_path / "client.mp4"
        target.write_bytes(b"x")
        link = vault / "link.mp4"
        link.symlink_to(target)

        assert unlink_inside([str(link)], vault) == 0
        assert target.exists()

    def test_a_file_already_gone_is_not_an_error(self, tmp_path):
        vault = tmp_path / "vault"
        vault.mkdir()
        assert unlink_inside([str(vault / "gone.mp4")], vault) == 0


class TestNormalizeIds:
    def test_canonical_strings(self):
        assert normalize_ids(["A3BB189E-8BF9-3888-9912-ACE4E6543002"]) == ["a3bb189e-8bf9-3888-9912-ace4e6543002"]

    def test_a_malformed_id_raises(self):
        with pytest.raises(ValueError):
            normalize_ids(["not-a-uuid"])


class TestStandardLibraryOnly:
    def test_the_module_imports_nothing_outside_the_standard_library(self):
        """The web gateway imports this module without the engine's dependencies."""
        import sys
        tree = ast.parse(Path(removal_sql.__file__).read_text())
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
        assert roots <= set(sys.stdlib_module_names)
