# Path: app/features/source_removal/utils/error_mapper.py

import logging

from app.core.database import exceptions as db_exc
from app.features.source_removal import exceptions as exc

logger = logging.getLogger(__name__)


def map_source_removal_error(e: Exception, context: str = "") -> Exception:
    """Translates database and input exceptions into Source Removal exceptions."""
    if isinstance(e, exc.SourceRemovalError):
        return e

    suffix = f" | Context: {context}" if context else ""

    if isinstance(e, (db_exc.DataError, db_exc.IntegrityError, ValueError)):
        return exc.SourceRemovalDataError(f"The source could not be removed: {e}{suffix}", original_exception=e)

    if isinstance(e, db_exc.DatabaseError):
        return exc.SourceRemovalSystemError(
            f"Sources cannot be removed due to a database failure: {e}{suffix}", original_exception=e
        )

    logger.error(f"Unhandled Source Removal error: {e}", exc_info=True)
    return exc.SourceRemovalError(f"Unexpected failure in Source Removal: {e}{suffix}", original_exception=e)
