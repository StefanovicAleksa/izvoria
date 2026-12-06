# Path: app/features/source_removal/utils/removal_sql.py
"""
What a source owns, in one place: the SQL that finds every vault file of a source, the rule for a source a stopped
batch left unfinished, and the safe unlink of vault files.

STANDARD LIBRARY ONLY. The web gateway on the VPS imports this module (through web_deploy/common/source_removal.py)
without the engine's dependencies; keep it that way, like app/features/storage/utils/upload_record.py.

The SQL uses psycopg2's %(name)s placeholders: the gateway runs it on a raw connection, the appliance through
SQLAlchemy's exec_driver_sql, both on psycopg2.
"""

import logging
import uuid
from pathlib import Path
from typing import Iterable, List

logger = logging.getLogger(__name__)

# Every vault file of the given sources: the original, its extracted audio, per-chunk clips and the frames visual
# analysis read (file ids inside extracted_chunk_frames.frames). Returns (files.id, files.file_path).
SOURCE_FILES_SQL = """
WITH matched AS (SELECT id, file_id FROM sources WHERE id = ANY(%(source_ids)s::uuid[]))
SELECT f.id, f.file_path FROM files f WHERE f.id IN (
    SELECT file_id FROM matched
    UNION SELECT extracted_file_id FROM audio_extractions WHERE source_id IN (SELECT id FROM matched)
    UNION SELECT extracted_file_id FROM video_clips WHERE source_id IN (SELECT id FROM matched)
    UNION SELECT (frame ->> 'file_id')::uuid
          FROM extracted_chunk_frames e, jsonb_array_elements(
              CASE WHEN jsonb_typeof(e.frames) = 'array' THEN e.frames ELSE '[]'::jsonb END) AS frame
          WHERE e.source_id IN (SELECT id FROM matched) AND frame ? 'file_id'
)
"""

EXISTING_SOURCES_SQL = "SELECT id FROM sources WHERE id = ANY(%(source_ids)s::uuid[])"

# A source of a stopped batch that never reached the index: created while the batch ran, and without a single chunk
UNFINISHED_SOURCES_SQL = """
SELECT s.id FROM sources s
WHERE s.created_at >= %(since)s
  AND NOT EXISTS (SELECT 1 FROM vector_chunks c WHERE c.source_id = s.id)
"""

# The delete, in this order: the ingestion bookkeeping points at the source without a cascade; every derived row
# goes with the source (ON DELETE CASCADE); then the original and extracted files, which nothing references any more.
DELETE_JOBS_SQL = "DELETE FROM jobs WHERE source_id = ANY(%(source_ids)s::uuid[])"
DELETE_SOURCES_SQL = "DELETE FROM sources WHERE id = ANY(%(source_ids)s::uuid[])"
DELETE_FILES_SQL = "DELETE FROM files WHERE id = ANY(%(file_ids)s::uuid[])"


def normalize_ids(source_ids: Iterable) -> List[str]:
    """Canonical UUID strings; raises ValueError on a malformed id."""
    return [str(uuid.UUID(str(s))) for s in source_ids]


def unlink_inside(paths: Iterable[str], vault_root: Path) -> int:
    """
    Deletes each file that lies inside the vault (never through a symlink, never outside it), then the folders left
    empty, up to the vault itself. Returns how many files were removed.
    """
    root = Path(vault_root).resolve()
    removed = 0
    for raw in paths:
        path = Path(raw)
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if root not in resolved.parents or path.is_symlink():
            logger.warning(f"Not removing {raw}: it is not a file inside {root}.")
            continue
        try:
            resolved.unlink()
            removed += 1
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning(f"Could not remove {raw}: {exc}")
            continue
        parent = resolved.parent
        while parent != root and root in parent.parents:
            try:
                parent.rmdir()  # only when empty
            except OSError:
                break
            parent = parent.parent
    return removed
