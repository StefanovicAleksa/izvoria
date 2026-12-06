# Path: frontend/izvoria_desktop/data/glossary_catalog.py

"""
The glossaries a Video or Audio batch can use, and which one each language used last.

Glossaries are files: the shipped ones in `data/glossaries/<language>/<industry>.json` (part of the repo, never
written to), and the ones the user imported in `<data>/glossaries/<language>/` beside the appliance's own data.
An imported file is checked by `scripts/validate_glossary.py`, the same check the web version's owner console runs,
and named by the web's rule (its "industry" key, or the file name, lowercased to letters, digits and underscores).

The choice per language is remembered in `<data>/glossary_choice.json`, like the active language: a firm's
vocabulary rarely changes between batches. At first, the language's default is the configured APPLIANCE_INDUSTRY
when that glossary exists for it, else GENERAL -- so a Serbian batch never fails on an English-only glossary.

Standard library only, plus the validator; the gateway hands in every path, so this module never imports `app.*`.
"""

import json
import logging
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from izvoria_desktop.domain.entities import GlossaryOption

logger = logging.getLogger(__name__)

GENERAL = "general"
BUILTIN_PREFIX = "builtin:"
IMPORTED_PREFIX = "imported:"
MAX_BYTES = 2 * 1024 * 1024
_KEY = re.compile(r"^[a-z0-9][a-z0-9_]{0,63}$")


class GlossaryImportError(ValueError):
    """A glossary file that cannot be imported; `problems` lists the validator's errors."""

    def __init__(self, message: str, problems: Optional[List[str]] = None):
        super().__init__(message)
        self.problems = list(problems or [])


def industry_key(raw: str) -> str:
    """The file name the engine looks for (APPLIANCE_INDUSTRY lowercased): letters, digits, underscores."""
    key = re.sub(r"[^a-z0-9]+", "_", (raw or "").strip().lower()).strip("_")
    if not _KEY.match(key):
        raise GlossaryImportError('The glossary needs an industry name (its "industry" key, or a file name).')
    return key


def _pretty(key: str) -> str:
    return key.replace("_", " ").title()


class GlossaryCatalog:
    def __init__(self, builtin_root: Path, imported_root: Path, state_file: Path, configured_industry: str = ""):
        self._builtin = Path(builtin_root)
        self._imported = Path(imported_root)
        self._state_file = Path(state_file)
        self._configured = (configured_industry or "").strip().lower()

    # ---------- listing ----------

    def options(self, language: str) -> List[GlossaryOption]:
        """GENERAL first, then the shipped glossaries of the language, then the imported ones."""
        found = [GlossaryOption(key=BUILTIN_PREFIX + GENERAL, name="General", industry="GENERAL")]
        for path in sorted((self._builtin / language).glob("*.json")):
            if path.stem == GENERAL:
                continue
            found.append(GlossaryOption(key=BUILTIN_PREFIX + path.stem, name=_pretty(path.stem),
                                        industry=path.stem.upper()))
        for path in sorted((self._imported / language).glob("*.json")):
            found.append(GlossaryOption(key=IMPORTED_PREFIX + path.stem, name=_pretty(path.stem),
                                        industry=path.stem.upper(), root=str(self._imported), imported=True))
        return found

    def find(self, language: str, key: Optional[str]) -> Optional[GlossaryOption]:
        return next((option for option in self.options(language) if option.key == key), None)

    # ---------- the remembered choice ----------

    def default(self, language: str) -> str:
        remembered = self._state().get(language)
        if remembered and self.find(language, remembered) is not None:
            return remembered
        configured = BUILTIN_PREFIX + self._configured if self._configured else ""
        if configured and self.find(language, configured) is not None:
            return configured
        return BUILTIN_PREFIX + GENERAL

    def remember(self, language: str, key: Optional[str]) -> None:
        state = self._state()
        if key:
            state[language] = key
        else:
            state.pop(language, None)
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._state_file.with_suffix(".tmp")
            temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
            temporary.replace(self._state_file)
        except OSError as exc:
            logger.warning(f"Could not remember the glossary choice: {exc}")

    def _state(self) -> Dict[str, str]:
        try:
            data = json.loads(self._state_file.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    # ---------- importing ----------

    def import_file(self, language: str, path: str) -> GlossaryOption:
        """Checks the file and copies it in; replaces an imported glossary of the same name."""
        source = Path(path)
        try:
            if source.stat().st_size > MAX_BYTES:
                raise GlossaryImportError(f"The glossary is larger than {MAX_BYTES // (1024 * 1024)} MB.")
            glossary = json.loads(source.read_text(encoding="utf-8"))
        except GlossaryImportError:
            raise
        except (OSError, ValueError) as exc:
            raise GlossaryImportError(f"The file could not be read as JSON: {exc}")
        if not isinstance(glossary, dict):
            raise GlossaryImportError("A glossary is a JSON object (base_terms, sub_domains, …).")
        if not glossary.get("base_terms") and not glossary.get("sub_domains"):
            raise GlossaryImportError("The glossary has no terms: it needs base_terms or sub_domains.")

        from scripts import validate_glossary
        findings = validate_glossary.check({language: glossary})
        if findings.errors:
            raise GlossaryImportError(f"The glossary has {len(findings.errors)} error(s).", findings.errors)

        key = industry_key(glossary.get("industry") or source.stem)
        if key == GENERAL:
            raise GlossaryImportError('"general" is the built-in glossary; give the file another name.')
        folder = self._imported / language
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, folder / f"{key}.json")
        for warning in findings.warnings:
            logger.info(f"Glossary {key}: {warning}")
        return GlossaryOption(key=IMPORTED_PREFIX + key, name=_pretty(key), industry=key.upper(),
                              root=str(self._imported), imported=True)
