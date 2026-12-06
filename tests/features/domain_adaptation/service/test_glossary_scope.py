# Path: tests/features/domain_adaptation/service/test_glossary_scope.py

import pytest

from app.core.config import settings
from app.features.domain_adaptation.domain.entities import GlossaryChoice
from app.features.domain_adaptation.exceptions.process import GlossaryManifestError
from app.features.domain_adaptation.service.glossary_scope import glossary_file, glossary_scope


class TestGlossaryScope:
    def test_none_changes_nothing(self):
        before = (settings.APPLIANCE_INDUSTRY, settings.GLOSSARY_PATH)
        with glossary_scope(None):
            assert (settings.APPLIANCE_INDUSTRY, settings.GLOSSARY_PATH) == before

    def test_sets_and_restores_the_glossary(self, tmp_path):
        (tmp_path / settings.APPLIANCE_LANGUAGE).mkdir()
        (tmp_path / settings.APPLIANCE_LANGUAGE / "firm_x.json").write_text("{}")
        before = (settings.APPLIANCE_INDUSTRY, settings.GLOSSARY_PATH)

        with glossary_scope(GlossaryChoice(industry="FIRM_X", root=str(tmp_path))):
            assert (settings.APPLIANCE_INDUSTRY, settings.GLOSSARY_PATH) == ("FIRM_X", str(tmp_path))
        assert (settings.APPLIANCE_INDUSTRY, settings.GLOSSARY_PATH) == before

    def test_restores_after_an_error(self, tmp_path):
        before = (settings.APPLIANCE_INDUSTRY, settings.GLOSSARY_PATH)
        with pytest.raises(RuntimeError):
            with glossary_scope(GlossaryChoice(industry="GENERAL")):
                raise RuntimeError("batch failed")
        assert (settings.APPLIANCE_INDUSTRY, settings.GLOSSARY_PATH) == before

    def test_general_needs_no_file(self):
        with glossary_scope(GlossaryChoice(industry="GENERAL", root="/nowhere")):
            assert settings.APPLIANCE_INDUSTRY == "GENERAL"

    def test_a_missing_file_fails_before_the_block(self, tmp_path):
        ran = []
        with pytest.raises(GlossaryManifestError):
            with glossary_scope(GlossaryChoice(industry="MISSING", root=str(tmp_path))):
                ran.append(True)
        assert ran == []

    def test_glossary_file_defaults_to_the_shipped_directory(self):
        path = glossary_file(GlossaryChoice(industry="PROP_TRADING_MACRO"), "en")
        assert path == settings.BASE_DIR / "data" / "glossaries" / "en" / "prop_trading_macro.json"
