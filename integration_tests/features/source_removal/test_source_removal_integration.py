# Path: integration_tests/features/source_removal/test_source_removal_integration.py

"""
Removing a source in the real database: every row ingestion made from it goes (the cascade, plus the jobs and the
extracted files the cascade misses), its vault files are unlinked, and nothing else is touched. The "unfinished"
rule keeps any source that reached the index.
"""

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text as sa_text

from app.features.context_unification.domain.entities import UnifiedChunk
from app.features.rag_storage.data.postgres_rag_repo import PostgresRagRepository
from app.features.source_removal.data.source_removal_repository import PostgresSourceRemovalRepository
from app.features.source_removal.service.source_removal_api import SourceRemovalAPI
from app.features.storage.data.models import FileModel, SourceModel

pytestmark = pytest.mark.integration


def _file(session, path) -> uuid.UUID:
    file_id = uuid.uuid4()
    session.add(FileModel(id=file_id, file_path=str(path), file_name=path.name, file_size_bytes=1,
                          mime_type="application/octet-stream"))
    session.flush()
    return file_id


def _source(session, vault, name, with_audio=True) -> uuid.UUID:
    original = vault / "2026" / "12" / f"{uuid.uuid4()}.mp4"
    original.parent.mkdir(parents=True, exist_ok=True)
    original.write_bytes(b"video")
    source_id = uuid.uuid4()
    session.add(SourceModel(id=source_id, name=name, source_type="video", content_hash=str(uuid.uuid4()),
                            file_id=_file(session, original), language="en"))
    session.flush()
    if with_audio:
        wav = original.with_suffix(".wav")
        wav.write_bytes(b"audio")
        session.execute(sa_text(
            "INSERT INTO audio_extractions (id, source_id, extracted_file_id, created_at) "
            "VALUES (:id, :sid, :fid, now())"), {"id": uuid.uuid4(), "sid": source_id, "fid": _file(session, wav)})
    session.execute(sa_text(
        "INSERT INTO jobs (id, job_type, source_id, status, input_params, output_params, created_at) "
        "VALUES (:id, 'file_ingest', :sid, 'completed', '{}', '{}', now())"), {"id": uuid.uuid4(), "sid": source_id})
    session.flush()
    return source_id


def _index(source_id):
    chunk = UnifiedChunk(chunk_id=uuid.uuid4(), start_sec=0, end_sec=30, text_payload="hello", raw_text="hello",
                         context_text="")
    PostgresRagRepository().replace_rag_chunks(source_id, [chunk], [[0.01] * 1024])


def _count(session, sql, **params) -> int:
    return session.execute(sa_text(sql), params).scalar()


class TestSourceRemovalIntegration:
    @pytest.fixture
    def vault(self, tmp_path):
        root = tmp_path / "vault"
        root.mkdir()
        return root

    @pytest.fixture
    def api(self, db_manager, vault):
        return SourceRemovalAPI(PostgresSourceRemovalRepository(db_manager), vault_root=vault)

    def test_removing_a_source_leaves_no_row_and_no_vault_file(self, db_manager, api, vault):
        with db_manager.session() as session:
            doomed = _source(session, vault, "doomed.mp4")
            kept = _source(session, vault, "kept.mp4")
        _index(doomed)
        _index(kept)

        report = api.remove([doomed])

        assert report.count == 1 and report.files_removed == 2
        with db_manager.session() as session:
            for table in ("sources", "jobs", "audio_extractions", "vector_chunks"):
                column = "id" if table == "sources" else "source_id"
                assert _count(session, f"SELECT count(*) FROM {table} WHERE {column} = :s", s=doomed) == 0
                assert _count(session, f"SELECT count(*) FROM {table} WHERE {column} = :s", s=kept) >= 1
            # kept's original and WAV remain; doomed's are gone
            assert _count(session, "SELECT count(*) FROM files WHERE file_path LIKE :v", v=f"{vault}%") == 2
        assert len([p for p in vault.rglob("*") if p.is_file()]) == 2

    def test_unfinished_means_created_since_and_never_indexed(self, db_manager, api, vault):
        since = datetime.now(timezone.utc) - timedelta(seconds=1)
        with db_manager.session() as session:
            unfinished = _source(session, vault, "half.mp4")
            finished = _source(session, vault, "done.mp4", with_audio=False)
        _index(finished)

        report = api.remove_unfinished(since)

        assert report.source_ids == [str(unfinished)]
        with db_manager.session() as session:
            assert _count(session, "SELECT count(*) FROM sources WHERE id = :s", s=finished) == 1
