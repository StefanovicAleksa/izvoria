# Canvas: desktop_enums_v1
# Path: frontend/izvoria_desktop/domain/enums.py

from enum import Enum


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ChatMode(str, Enum):
    """Which engine call a chat turn maps to."""
    SINGLE_PASS = "single_pass"      # IzvoriaEngine.chat()
    REASONING = "reasoning"  # IzvoriaEngine.chat_reasoned()


class SearchMode(str, Enum):
    STANDARD = "standard"   # IzvoriaEngine.search_standard()
    VERIFIED = "verified"   # IzvoriaEngine.search_verified()


class IngestMode(str, Enum):
    VIDEO = "video"   # IzvoriaEngine.ingest_videos()
    AUDIO = "audio"   # IzvoriaEngine.ingest_audios()
    DOCUMENT = "document"  # IzvoriaEngine.ingest_documents()
    IMAGE = "image"  # IzvoriaEngine.ingest_images()


class ReportMode(str, Enum):
    """Which engine call a research report maps to."""
    DEEP = "deep"              # IzvoriaEngine.execute_research_report()
    EXHAUSTIVE = "exhaustive"  # IzvoriaEngine.execute_iterative_research_report()


class ReportRunStatus(str, Enum):
    """Mirrors the engine's ReportStatus. A cancelled report is partial, not lost."""
    AWAITING_APPROVAL = "awaiting_approval"
    GATHERING = "gathering"
    WRITING = "writing"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class ApplianceStatus(str, Enum):
    """
    What the status bar shows. Mirrors EngineState, plus WORKING for a live call in flight:
    the engine stays ONLINE during search/chat, but the UI must not accept a second request
    while one is running (the VRAM pool holds a single model at a time).
    """
    OFFLINE = "offline"
    BOOTING = "booting"
    READY = "ready"
    WORKING = "working"
    INGESTING = "ingesting"
    RESEARCHING = "researching"
    ERROR = "error"


class MediaKind(str, Enum):
    """
    What the player was handed. A citation's path is a per-chunk clip when the chunk had one
    extracted, otherwise the whole original source file -- which decides whether the player
    seeks to the chunk's timestamp or just plays from the start.
    """
    CLIP = "clip"                # the file IS the chunk; play from 0
    FULL_SOURCE = "full_source"  # seek to start_sec, stop at end_sec
    DOCUMENT = "document"        # a PDF / DOCX / book; opens whole, the citation names the page, lines or section
    IMAGE = "image"              # a still image; opens in the image viewer, and the card shows a thumbnail
    UNRESOLVED = "unresolved"    # no physical path came back


class TurnOutcome(str, Enum):
    """
    Reasoned Answer returns either an answer or a question back at the user, and the
    clarification branch is the common case rather than an edge case.
    """
    ANSWERED = "answered"
    NEEDS_CLARIFICATION = "needs_clarification"
    FAILED = "failed"


class JobProgressState(str, Enum):
    """Mirrors what JobManager.run_job reports around each per-file unit of work."""
    STARTED = "started"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"   # a stopped batch's remaining jobs, refused before they started


class BatchStatus(str, Enum):
    """Where an ingestion batch is in the desktop's queue."""
    WAITING = "waiting"       # queued behind another batch
    RUNNING = "running"
    STOPPING = "stopping"     # stop asked; the current per-file job is finishing
    DONE = "done"
    STOPPED = "stopped"       # stopped by the user; unfinished files were removed again
    FAILED = "failed"
    CANCELLED = "cancelled"   # removed from the queue before it started

    @property
    def is_finished(self) -> bool:
        return self in (BatchStatus.DONE, BatchStatus.STOPPED, BatchStatus.FAILED, BatchStatus.CANCELLED)
