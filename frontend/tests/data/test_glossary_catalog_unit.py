# Path: frontend/tests/data/test_glossary_catalog_unit.py

"""Glossaries a batch can use: shipped and imported ones, the remembered choice, and the import check."""

import json

import pytest

from izvoria_desktop.data.glossary_catalog import GlossaryCatalog, GlossaryImportError

VALID = {"base_terms": ["basis point"],
         "sub_domains": {"RATES": {"anchor_words": ["yield"], "terms": ["Yield Curve"]}}}


@pytest.fixture
def catalog(tmp_path):
    builtin = tmp_path / "builtin"
    (builtin / "en").mkdir(parents=True)
    (builtin / "en" / "general.json").write_text("{}")
    (builtin / "en" / "prop_trading_macro.json").write_text(json.dumps(VALID))
    return GlossaryCatalog(builtin, tmp_path / "imported", tmp_path / "choice.json",
                           configured_industry="PROP_TRADING_MACRO")


class TestOptions:
    def test_general_first_then_the_languages_shipped_glossaries(self, catalog):
        keys = [o.key for o in catalog.options("en")]
        assert keys == ["builtin:general", "builtin:prop_trading_macro"]
        assert catalog.find("en", "builtin:prop_trading_macro").industry == "PROP_TRADING_MACRO"

    def test_a_language_without_glossaries_offers_general_only(self, catalog):
        assert [o.key for o in catalog.options("sr")] == ["builtin:general"]


class TestDefault:
    def test_the_configured_glossary_when_it_exists_for_the_language_else_general(self, catalog):
        assert catalog.default("en") == "builtin:prop_trading_macro"
        # Serbian has no prop_trading_macro: a batch must not fail on an English-only glossary
        assert catalog.default("sr") == "builtin:general"

    def test_the_choice_is_remembered_per_language(self, catalog, tmp_path):
        catalog.remember("en", "builtin:general")
        again = GlossaryCatalog(tmp_path / "builtin", tmp_path / "imported", tmp_path / "choice.json",
                                configured_industry="PROP_TRADING_MACRO")
        assert again.default("en") == "builtin:general"

    def test_a_remembered_glossary_that_is_gone_falls_back(self, catalog):
        catalog.remember("en", "imported:vanished")
        assert catalog.default("en") == "builtin:prop_trading_macro"


class TestImport:
    def test_a_valid_file_is_added_under_its_industry_name(self, catalog, tmp_path):
        source = tmp_path / "My Firm.json"
        source.write_text(json.dumps({**VALID, "industry": "Legal Disputes"}))

        option = catalog.import_file("en", str(source))

        assert (option.key, option.industry, option.imported) == ("imported:legal_disputes", "LEGAL_DISPUTES", True)
        assert (tmp_path / "imported" / "en" / "legal_disputes.json").exists()
        assert option.root == str(tmp_path / "imported")
        assert "imported:legal_disputes" in [o.key for o in catalog.options("en")]

    def test_not_json_is_refused(self, catalog, tmp_path):
        source = tmp_path / "bad.json"
        source.write_text("{nope")
        with pytest.raises(GlossaryImportError):
            catalog.import_file("en", str(source))

    def test_validator_errors_are_listed(self, catalog, tmp_path):
        source = tmp_path / "broken.json"
        source.write_text(json.dumps({"base_terms": ["x"], "sub_domains": {"lower case": {"anchor_words": [],
                                                                                           "terms": []}}}))
        with pytest.raises(GlossaryImportError) as raised:
            catalog.import_file("en", str(source))
        assert raised.value.problems

    def test_general_cannot_be_replaced(self, catalog, tmp_path):
        source = tmp_path / "general.json"
        source.write_text(json.dumps(VALID))
        with pytest.raises(GlossaryImportError):
            catalog.import_file("en", str(source))
