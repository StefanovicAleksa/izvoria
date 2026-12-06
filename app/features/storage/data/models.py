# filename: app/features/storage/data/models.py
import uuid
from datetime import datetime, timezone
from sqlalchemy import BigInteger, String, ForeignKey, Boolean, Integer, DateTime
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from typing import Optional

from app.core.database.data.engine import Base

class FileModel(Base):
    __tablename__ = "files"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)

    file_path: Mapped[str] = mapped_column(String, nullable=False)
    file_name: Mapped[str] = mapped_column(String, nullable=False)
    # BIGINT: a long 1080p recording is several GiB, past INTEGER's 2 GiB (migration 0008)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    mime_type: Mapped[str] = mapped_column(String, nullable=True)
    file_metadata: Mapped[dict] = mapped_column(JSONB, nullable=False, server_default='{}')

    is_processed: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    # Single back-reference
    source: Mapped["SourceModel"] = relationship(back_populates="file", uselist=False)

class SourceModel(Base):
    __tablename__ = "sources"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String, nullable=False)
    source_type: Mapped[str] = mapped_column(String, nullable=False)
    content_hash: Mapped[str] = mapped_column(String, unique=True, nullable=False, index=True)
    # The language the file was ingested in ("sr"). NULL while nothing binds it: a file whose speech failed the
    # language check is un-stamped, so ingesting it again with the right language starts clean.
    language: Mapped[Optional[str]] = mapped_column(String, nullable=True)

    # Reversed FK: Source depends on File. unique=True enforces the 1-to-1 constraint.
    file_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("files.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True
    )

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    file: Mapped["FileModel"] = relationship(back_populates="source", lazy="joined", uselist=False)