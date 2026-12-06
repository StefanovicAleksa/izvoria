# Path: app/features/domain_adaptation/service/glossary_scope.py

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from app.core.config import settings
from app.features.domain_adaptation.domain.entities import GlossaryChoice
from app.features.domain_adaptation.exceptions.process import GlossaryManifestError

logger = logging.getLogger(__name__)

GENERAL = "GENERAL"


def glossary_file(choice: GlossaryChoice, language: str) -> Path:
    """Where the chosen glossary lives for `language`."""
    base = Path(choice.root) if choice.root else settings.BASE_DIR / "data" / "glossaries"
    return base / language / f"{choice.industry.lower()}.json"


@contextmanager
def glossary_scope(choice: Optional[GlossaryChoice]) -> Iterator[None]:
    """
    Makes `choice` the glossary of everything inside the block (domain adaptation's hotwords, phonetic correction's
    dictionary), restoring the previous settings afterwards. Changing the global settings is safe only because an
    appliance ingests one batch at a time and nothing else reads the glossary meanwhile; the hosted concurrent
    engines refuse ingestion outright. None leaves the settings as they are.

    Fails at once, before any work, when the chosen glossary has no file for the active language, so a batch can't
    run for an hour and then stop at domain adaptation.
    """
    if choice is None:
        yield
        return
    industry = choice.industry.strip() or GENERAL
    if industry.upper() != GENERAL:
        path = glossary_file(choice, settings.APPLIANCE_LANGUAGE)
        if not path.is_file():
            raise GlossaryManifestError(
                f"The glossary '{industry}' has no file for language '{settings.APPLIANCE_LANGUAGE}' ({path})."
            )
    previous = (settings.APPLIANCE_INDUSTRY, settings.GLOSSARY_PATH)
    settings.APPLIANCE_INDUSTRY = industry
    settings.GLOSSARY_PATH = choice.root or ""
    logger.info(f"Ingesting with glossary {industry}" + (f" from {choice.root}" if choice.root else ""))
    try:
        yield
    finally:
        settings.APPLIANCE_INDUSTRY, settings.GLOSSARY_PATH = previous
