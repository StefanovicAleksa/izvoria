# Path: app/features/source_removal/exceptions/database.py

from .base import SourceRemovalError


class SourceNotFoundError(SourceRemovalError):
    """Raised when the source to remove does not exist (already removed, or never ingested)."""
    pass


class SourceRemovalDataError(SourceRemovalError):
    """Raised when a source id is malformed or the delete violates a constraint."""
    pass


class SourceRemovalSystemError(SourceRemovalError):
    """Raised when the database is unavailable while removing sources."""
    pass
