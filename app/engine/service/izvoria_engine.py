# Canvas: izvoria_engine_v4
# Path: app/engine/service/izvoria_engine.py

import logging
import threading
import time
import uuid
import gc
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union


from app.core.config import settings
from app.core.language.service.language_api import active_language
from app.core.database.domain.interfaces import IDatabaseManager
from app.core.database.service.manager import db_manager
from app.core.database.service.migrations import upgrade_to_head
from app.core.model_manager.service.async_model_service import AsyncModelService

from app.engine.domain.interfaces import IIzvoriaEngine
from app.engine.domain.enums import EngineState
from app.engine.domain.entities import IngestionReport, StorageCompactionReport
from app.engine.exceptions.base import EngineError
from app.engine.exceptions.lifecycle import EngineOfflineError, EngineBusyError, LiveCallCancelled
from app.engine.utils.error_mapper import map_engine_error
from app.engine.utils.conversation_history import build_conversation_history, history_chunks_newest_first

from app.features.storage.service.storage_api import StorageAPI
from app.features.clip_extractor.service.extractor_api import ClipExtractorAPI
from app.features.media_compaction.domain.entities import CompactionStatus
from app.features.storage.domain.entities import Source, SourceType
from app.features.rag_retrieval.domain.entities import RetrievedChunk, SearchQuery, SearchResult
from app.features.rag_retrieval.service.retrieval_api import RetrievalAPI
from app.features.qa_generation.domain.entities import QAResponse, ConversationHistory
from app.features.session_memory.service.session_memory_api import SessionMemoryAPI
from app.features.session_memory.domain.enums import SessionTurnMode
from app.features.session_memory.domain.entities import SessionSummary, SessionTurn
from app.features.search_history.service.search_history_api import SearchHistoryAPI
from app.features.search_history.domain.entities import SearchRecord, SearchRecordSummary
from app.features.search_history.domain.enums import SearchHistoryMode
from app.core.jobs.domain.entities import CancellationToken
from app.core.jobs.service.manager import JobManager
from app.features.domain_adaptation.domain.entities import GlossaryChoice
from app.features.domain_adaptation.service.glossary_scope import glossary_scope
from app.features.scanner.utils.filters import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from app.features.source_removal.domain.entities import SourceRemovalReport
from app.features.source_removal.service.source_removal_api import SourceRemovalAPI
from app.orchestration.exceptions.workflow import IngestionCancelled
from app.features.deep_research_report.domain.entities import (
    CorpusDigest, Report, ReportSummary, ResearchPlan, ResearchPlanProposal,
)
from app.features.deep_research_report.domain.enums import ReportStatus
from app.features.deep_research_report.service.report_api import ReportAuthoringAPI

from app.orchestration.service.pipelines.batch_media_pipeline import BatchMediaPipeline
from app.orchestration.service.pipelines.batch_audio_pipeline import BatchAudioPipeline
from app.orchestration.service.pipelines.batch_document_pipeline import BatchDocumentPipeline
from app.orchestration.service.pipelines.batch_image_pipeline import BatchImagePipeline
from app.features.rag_storage.service.storage_api import RAGStorageService
from app.features.source_profile.domain.entities import ProfiledSource, SourceProfile
from app.features.source_profile.service.source_profile_api import SourceProfileAPI
from app.orchestration.service.phases.storage_compaction_phase import StorageCompactionPhase
from app.orchestration.service.pipelines.live_retrieval_pipeline import LiveRetrievalPipeline
from app.orchestration.service.pipelines.live_verified_retrieval_pipeline import LiveVerifiedRetrievalPipeline
from app.orchestration.service.pipelines.live_qa_pipeline import LiveQAPipeline
from app.orchestration.service.pipelines.live_reasoning_pipeline import LiveReasoningPipeline
from app.orchestration.service.pipelines.deep_research_report_pipeline import DeepResearchReportPipeline
from app.orchestration.domain.enums import PipelinePhase, PhaseStatus
from app.orchestration.domain.entities import PhaseBatchResult, ReasonedChatResponse

logger = logging.getLogger(__name__)



# The token a caller asked live calls in this context to use (live_cancel_scope), and the token of the live call
# running in this context. Per context, not per engine: a concurrent engine runs many users' calls at once.
_requested_live_token: ContextVar[Optional[CancellationToken]] = ContextVar("izvoria_requested_live_token",
                                                                             default=None)
_current_live_token: ContextVar[Optional[CancellationToken]] = ContextVar("izvoria_current_live_token", default=None)


@contextmanager
def live_cancel_scope(token: CancellationToken):
    """
    Live calls made inside this block (search, chat, reasoned chat, report scoping) stop when `token` is cancelled:
    at their next step, with LiveCallCancelled, recording nothing. How a caller that serves many users on one
    engine (the hosted API) cancels one request; a one-call-at-a-time engine also has cancel_live().
    """
    reset = _requested_live_token.set(token)
    try:
        yield
    finally:
        _requested_live_token.reset(reset)

class IzvoriaEngine(IIzvoriaEngine):
    """
    The unified Facade for the Izvoria AI Appliance.
    Strictly coordinates State Locks and isolates pipelines.
    """

    def __init__(
            self,
            async_model_service: AsyncModelService,
            media_pipeline: BatchMediaPipeline,
            audio_pipeline: BatchAudioPipeline,
            live_pipeline: LiveRetrievalPipeline,
            live_verified_pipeline: LiveVerifiedRetrievalPipeline,
            live_qa_pipeline: LiveQAPipeline,
            storage_api: StorageAPI,
            live_reasoning_pipeline: Optional[LiveReasoningPipeline] = None,
            session_memory_api: Optional[SessionMemoryAPI] = None,
            retrieval_api: Optional[RetrievalAPI] = None,
            research_report_pipeline: Optional[DeepResearchReportPipeline] = None,
            report_api: Optional[ReportAuthoringAPI] = None,
            document_pipeline: Optional[BatchDocumentPipeline] = None,
            image_pipeline: Optional[BatchImagePipeline] = None,
            search_history_api: Optional[SearchHistoryAPI] = None,
            database: Optional[IDatabaseManager] = None,
            owns_model_service: bool = True,
            concurrent_live: Optional[bool] = None,
            report_max_concurrent: Optional[int] = None,
            clip_extractor_api: Optional[ClipExtractorAPI] = None,
            storage_compaction_phase: Optional[StorageCompactionPhase] = None,
            source_profile_api: Optional[SourceProfileAPI] = None,
            rag_storage_service: Optional[RAGStorageService] = None,
            source_removal_api: Optional[SourceRemovalAPI] = None,
            job_manager: Optional[JobManager] = None
    ):
        """
        `database` is the firm's database on the hosted API (default: the appliance's). `owns_model_service=False`
        means the models are shared with other engines (one per firm) and outlive this one: stopping it frees
        none of them. `concurrent_live` (default ENGINE_CONCURRENT_LIVE) lets live calls and up to
        `report_max_concurrent` reports run at once instead of each report holding the engine exclusively; it
        needs a model service whose live models are pinned or external, which the orchestrator enforces.
        """
        self._async_service = async_model_service
        self._media_pipeline = media_pipeline
        self._audio_pipeline = audio_pipeline
        self._live_pipeline = live_pipeline
        self._live_verified_pipeline = live_verified_pipeline
        self._live_qa_pipeline = live_qa_pipeline
        self._storage_api = storage_api
        self._live_reasoning_pipeline = live_reasoning_pipeline
        self._session_memory_api = session_memory_api
        self._retrieval_api = retrieval_api
        self._research_report_pipeline = research_report_pipeline
        self._report_api = report_api
        self._document_pipeline = document_pipeline
        self._image_pipeline = image_pipeline
        self._search_history_api = search_history_api
        self._database = database
        self._owns_model_service = owns_model_service
        self._clip_extractor_api = clip_extractor_api
        self._storage_compaction_phase = storage_compaction_phase
        self._source_profile_api = source_profile_api
        self._rag_storage_service = rag_storage_service
        self._source_removal_api = source_removal_api
        self._job_manager = job_manager
        # The running batch's stop signal; set from whichever thread asks to stop (cancel_ingestion)
        self._ingest_cancel: Optional[CancellationToken] = None
        self._concurrent = settings.ENGINE_CONCURRENT_LIVE if concurrent_live is None else concurrent_live
        self._report_cap = max(1, report_max_concurrent if report_max_concurrent is not None
                               else settings.REPORT_MAX_CONCURRENT)
        # Live calls in progress, for require_idle and the hosted API's health (idle shutdown)
        self._inflight = 0

        self._state = EngineState.OFFLINE
        self._state_lock = threading.RLock()
        # Live cancellation tokens, keyed by report id. Guarded by the same lock as the state, and set
        # from whichever thread asked to stop -- never from the one running the report.
        self._research_cancels: Dict[uuid.UUID, CancellationToken] = {}
        # The running live call's stop signal (cancel_live). Only on an engine that runs one live call at a time:
        # the job manager's ambient token is one per engine, so concurrent requests would cancel each other.
        self._live_cancel: Optional[CancellationToken] = None

    # ==========================================
    # LIFECYCLE MANAGEMENT
    # ==========================================

    def start(self) -> None:
        with self._state_lock:
            if self._state != EngineState.OFFLINE:
                return

            self._state = EngineState.BOOTING
            logger.info("Booting Izvoria Enterprise AI Engine...")

            try:
                # Creates a fresh database, or brings an existing one to this build's schema without touching its data
                upgrade_to_head(self._db.get_engine())

                self._force_aggressive_garbage_collection()

                self._state = EngineState.ONLINE
                logger.info("Izvoria Engine is ONLINE and ready for tasks.")

            except Exception as e:
                self._state = EngineState.ERROR
                raise map_engine_error(e, context="Starting Engine")

    def stop(self) -> None:
        with self._state_lock:
            if self._state == EngineState.OFFLINE:
                return

            logger.info("Shutting down Izvoria Engine...")
            try:
                self._force_aggressive_garbage_collection()

                # Waits out any preload still loading, then frees every resident model. A model a live call left
                # resident (release_after=False) would otherwise stay in VRAM past this engine, and a rebuilt
                # engine's new orchestrator could neither see nor evict it.
                if self._owns_model_service:
                    self._async_service.shutdown()
                    self._async_service.release_all()
                self._db.dispose()

                self._state = EngineState.OFFLINE
                logger.info("Izvoria Engine is securely OFFLINE.")
            except Exception as e:
                self._state = EngineState.ERROR
                raise map_engine_error(e, context="Stopping Engine")

    @property
    def _db(self) -> IDatabaseManager:
        return self._database or db_manager

    def get_state(self) -> EngineState:
        with self._state_lock:
            return self._state

    @property
    def active_language(self) -> str:
        """The language the next ingestion batch is indexed in and answers are written in."""
        return active_language()

    def require_idle(self) -> None:
        """Raises EngineBusyError unless no job holds the engine: the only time its language may change."""
        with self._state_lock:
            if self._state in (EngineState.BOOTING, EngineState.INGESTING, EngineState.RESEARCHING):
                raise EngineBusyError(
                    f"The appliance is {self._state.value}. Switch languages once it has finished."
                )
            if self._inflight or self._research_cancels:
                raise EngineBusyError("A question or report is still being answered. Try again once it has finished.")

    def busy_snapshot(self) -> Dict[str, int]:
        """What this engine is doing right now: live calls and research reports in progress."""
        with self._state_lock:
            return {"inflight": self._inflight, "reports_running": len(self._research_cancels)}

    @contextmanager
    def _live_call(self):
        """
        Admits a live call (search, chat, reasoned chat, report scoping) and counts it while it runs.

        Every live call has a cancel token: the caller's (live_cancel_scope) or its own. It is the job manager's
        token for this context, so every job not yet started raises JobCancelled once it is cancelled. On a
        one-call-at-a-time engine it is also the batch-wide ambient token, which cancel_live() reaches.
        """
        self._enforce_online_state()
        token = _requested_live_token.get() or CancellationToken()
        with self._state_lock:
            self._inflight += 1
            if not self._concurrent:
                self._live_cancel = token
        current = _current_live_token.set(token)
        try:
            jobs = self._job_manager
            ambient = jobs.cancellation(token) if jobs is not None and not self._concurrent else nullcontext()
            scoped = jobs.call_cancellation(token) if jobs is not None else nullcontext()
            with ambient, scoped:
                yield
        finally:
            _current_live_token.reset(current)
            with self._state_lock:
                self._inflight -= 1
                if self._live_cancel is token:
                    self._live_cancel = None

    def cancel_live(self) -> bool:
        """
        Stops the live call in progress (search, chat, reasoned chat or report scoping), and says whether one was
        running. Safe from any thread: it only sets an Event.

        The call stops at its next step. A generation already under way finishes first (llama.cpp's call cannot
        be interrupted), but its answer is thrown away and nothing is recorded. Never on a concurrent engine,
        which runs many calls at once: cancel one there through the token given to live_cancel_scope.
        """
        with self._state_lock:
            token = self._live_cancel
        if token is None:
            return False
        logger.info("Cancelling the live call in progress at its next step.")
        token.cancel()
        return True

    @staticmethod
    def _live_cancelled() -> bool:
        token = _current_live_token.get()
        return token is not None and token.is_cancelled

    def _check_live_cancelled(self, what: str) -> None:
        """Raised after the pipeline returns too: a cancel during its last step must still drop the result."""
        if self._live_cancelled():
            raise LiveCallCancelled(f"{what} was cancelled.")

    def _live_failure(self, e: Exception, context: str) -> EngineError:
        """
        The exception a failed live call raises. A cancelled one is LiveCallCancelled whatever the pipeline wrapped
        JobCancelled in, and keeps the warm models: it stopped between steps, so nothing was left half-held.
        """
        if isinstance(e, LiveCallCancelled):
            return e
        if self._live_cancelled():
            return LiveCallCancelled(f"{context} was cancelled.", original_exception=e)
        self._release_models_after_failure()
        return map_engine_error(e, context=context)

    # ==========================================
    # VRAM ORCHESTRATION GUARDS
    # ==========================================

    def _prepare_for_ingestion(self) -> CancellationToken:
        """Locks the engine for batch processing."""
        if self._concurrent:
            raise EngineBusyError(
                "This engine serves live questions to several users at once; ingestion runs in the ingestion "
                "worker, one batch at a time."
            )
        with self._state_lock:
            if self._state == EngineState.OFFLINE:
                raise EngineOfflineError("Cannot ingest media: Engine is offline.")
            if self._state == EngineState.INGESTING:
                raise EngineBusyError("Cannot ingest media: Hardware is currently locked by another ingestion process.")
            if self._state == EngineState.RESEARCHING:
                raise EngineBusyError(
                    "Cannot ingest media: a Deep Research Report run is holding the GPU. Stop it first."
                )
            self._state = EngineState.INGESTING
            token = CancellationToken()
            self._ingest_cancel = token

        logger.info("Locking Engine for batch ingestion...")
        try:
            # Chat and report models stay warm between calls; ingestion starts from an empty GPU
            self._async_service.release_all()
            self._force_aggressive_garbage_collection()
        except Exception as e:
            with self._state_lock:
                self._state = EngineState.ONLINE
                self._ingest_cancel = None
            raise map_engine_error(e, context="VRAM Eviction for Ingestion")
        return token

    def _cleanup_after_ingestion(self) -> None:
        """Unlocks the engine and clears any lingering pipeline artifacts."""
        try:
            logger.info("Batch ingestion finished. Purging pipeline artifacts from VRAM...")
            self._async_service.release_all()
            self._force_aggressive_garbage_collection()
        except Exception as e:
            logger.error(f"Failed to cleanly purge VRAM: {e}")
        finally:
            with self._state_lock:
                self._state = EngineState.ONLINE
                self._ingest_cancel = None

    def _force_aggressive_garbage_collection(self) -> None:
        """Forces the destruction of stale memory objects holding heavy weights."""
        gc.collect()
        if self._concurrent:
            # The pinned models keep their activation memory reserved between requests; emptying the CUDA
            # cache would hand it to the ingestion worker and the next request's spike would not fit
            return
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except ImportError:
            pass

    # ==========================================
    # BATCH PIPELINE DELEGATION
    # ==========================================

    def ingest_videos(self, target_path: str) -> IngestionReport:
        return self.ingest(SourceType.VIDEO, target_path)

    def ingest_audios(self, target_path: str) -> IngestionReport:
        return self.ingest(SourceType.AUDIO, target_path)

    def ingest_documents(self, target_path: str) -> IngestionReport:
        return self.ingest(SourceType.DOCUMENT, target_path)

    def ingest_images(self, target_path: str) -> IngestionReport:
        return self.ingest(SourceType.IMAGE, target_path)

    def ingest(self, kind: SourceType, targets: Union[str, Sequence[str]],
               glossary: Optional[GlossaryChoice] = None) -> IngestionReport:
        """
        Ingests one batch of `kind` from a folder, or from any mix of files and folders. Files of other kinds are
        left out and counted (`skipped_by_kind`). `glossary` picks the batch's glossary (video and audio only);
        None keeps the configured one.

        The batch can be stopped from another thread with cancel_ingestion(). A stopped batch removes again every
        source it created that never reached the index (its rows and vault files; sources that existed before the
        batch are never touched), and returns a report with `cancelled=True`. Because the pipelines run each step
        across the whole batch, a stop before indexing keeps nothing new from it.
        """
        pipeline_call = self._pipeline_for(kind)
        label = targets if isinstance(targets, str) else "; ".join(str(t) for t in targets)
        token = self._prepare_for_ingestion()
        started_at = datetime.now(timezone.utc)
        start_time = time.time()
        errors: Dict[str, str] = {}
        metrics: Dict[str, int] = {"scanned": 0, "success": 0, "failed": 0, "vectors": 0, "clips": 0}
        results: Dict[PipelinePhase, PhaseBatchResult] = {}
        removed = 0

        try:
            ambient = self._job_manager.cancellation(token) if self._job_manager is not None else nullcontext()
            try:
                with ambient, glossary_scope(glossary if kind in (SourceType.VIDEO, SourceType.AUDIO) else None):
                    results = pipeline_call(targets, token)
            except IngestionCancelled as stopped:
                results = stopped.partial_results
            except Exception as e:
                if not token.is_cancelled:
                    raise map_engine_error(e, context=f"{kind.value.title()} Ingestion [{label}]")
                # Anything a stop made fail on its way out is part of the stop, not an error of its own
                logger.info(f"Ingestion stopped; {type(e).__name__} raised while winding down: {e}")
            self._aggregate_metrics(results, errors, metrics)
            if token.is_cancelled:
                removed = self._remove_unfinished(started_at)
        finally:
            self._cleanup_after_ingestion()

        report = self._build_report(label, metrics, errors, time.time() - start_time)
        files_of_kind, skipped = self._kind_counts(results, kind)
        return report.model_copy(update={
            "files_of_kind": files_of_kind, "skipped_by_kind": skipped,
            "cancelled": token.is_cancelled, "removed_unfinished": removed,
        })

    def cancel_ingestion(self) -> bool:
        """
        Asks the running batch to stop at its next checkpoint (the end of the current per-file job). Only sets a
        flag, so it is safe from any thread, mid-batch. Returns False when no batch is running.
        """
        with self._state_lock:
            token = self._ingest_cancel
        if token is None:
            return False
        token.cancel()
        logger.info("Ingestion stop requested.")
        return True

    def delete_source(self, source_id: Union[str, uuid.UUID]) -> SourceRemovalReport:
        """
        Removes an ingested file with everything ingestion made from it: transcript, chunks, clips, frames, profile,
        jobs and its vault files. Refused while a batch is ingesting (it may be using the source) and while the engine
        is not running. Allowed beside a report run: a report keeps its own copy of the evidence it cites.
        """
        if self._source_removal_api is None:
            raise EngineOfflineError("Source removal is not wired into this engine instance.")
        with self._state_lock:
            if self._state in (EngineState.OFFLINE, EngineState.BOOTING, EngineState.ERROR):
                raise EngineOfflineError("Cannot delete a file: the engine is not running.")
            if self._state == EngineState.INGESTING:
                raise EngineBusyError("Cannot delete a file while a batch is being ingested. Try again once it has finished.")
            self._inflight += 1
        try:
            return self._source_removal_api.remove([source_id])
        except Exception as e:
            raise map_engine_error(e, context=f"Deleting source [{source_id}]")
        finally:
            with self._state_lock:
                self._inflight -= 1

    def _pipeline_for(self, kind: SourceType):
        """(targets, cancel token) -> phase results, for the pipeline that ingests `kind`."""
        if kind == SourceType.VIDEO:
            return lambda targets, token: self._media_pipeline.process(targets, SourceType.VIDEO, cancel_token=token)
        if kind == SourceType.AUDIO:
            return lambda targets, token: self._audio_pipeline.process(targets, cancel_token=token)
        if kind == SourceType.DOCUMENT:
            if self._document_pipeline is None:
                raise EngineOfflineError("Document ingestion is not wired into this engine instance.")
            return lambda targets, token: self._document_pipeline.process(targets, cancel_token=token)
        if kind == SourceType.IMAGE:
            if self._image_pipeline is None:
                raise EngineOfflineError("Image ingestion is not wired into this engine instance.")
            return lambda targets, token: self._image_pipeline.process(targets, cancel_token=token)
        raise ValueError(f"Nothing ingests files of type {kind}.")

    def _remove_unfinished(self, started_at: datetime) -> int:
        """After a stop: wait out preloads still loading, then remove what the batch left unindexed."""
        try:
            self._async_service.wait_for_preloads()
        except Exception as e:
            logger.error(f"Waiting for preloads after a stop failed: {e}")
        if self._source_removal_api is None:
            logger.warning("A stopped batch's unfinished sources stay: source removal is not wired in.")
            return 0
        try:
            return self._source_removal_api.remove_unfinished(started_at).count
        except Exception as e:
            logger.error(f"Removing the stopped batch's unfinished files failed: {e}")
            return 0

    @staticmethod
    def _kind_of(path: str) -> str:
        from app.features.document_conversion.service.conversion_api import DOCUMENT_KINDS
        suffix = Path(path).suffix.lower()
        if suffix in VIDEO_EXTENSIONS:
            return "video"
        if suffix in AUDIO_EXTENSIONS:
            return "audio"
        if suffix in DOCUMENT_KINDS:
            return "document"
        if suffix in IMAGE_EXTENSIONS:
            return "image"
        return "other"

    @classmethod
    def _kind_counts(cls, results: Dict[PipelinePhase, PhaseBatchResult], kind: SourceType) -> Tuple[int, Dict[str, int]]:
        scan = results.get(PipelinePhase.SCAN) if results else None
        own = kind.value.lower()
        of_kind, skipped = 0, {}
        for path in (scan.items if scan else []):
            found = cls._kind_of(str(path))
            if found == own:
                of_kind += 1
            else:
                skipped[found] = skipped.get(found, 0) + 1
        return of_kind, skipped

    # ==========================================
    # LIVE INFERENCE DELEGATION
    # ==========================================

    def search_standard(self, query: SearchQuery, owner_id: Optional[str] = None) -> SearchResult:
        with self._live_call():
            try:
                search_id = uuid.uuid4()
                result = self._live_pipeline.execute_search(search_id, query)
                self._check_live_cancelled("Standard Search")
                self._resolve_physical_paths(result)
            except Exception as e:
                raise self._live_failure(e, f"Standard Search [{query.prompt}]")
            self._record_search(query, SearchHistoryMode.STANDARD, result, owner_id)
            return result

    def search_verified(self, query: SearchQuery, owner_id: Optional[str] = None) -> SearchResult:
        with self._live_call():
            try:
                search_id = uuid.uuid4()
                result = self._live_verified_pipeline.execute_verified_search(search_id, query)
                self._check_live_cancelled("Verified Search")
                self._resolve_physical_paths(result)
            except Exception as e:
                raise self._live_failure(e, f"Verified Search [{query.prompt}]")
            self._record_search(query, SearchHistoryMode.VERIFIED, result, owner_id)
            return result

    def _record_search(self, query: SearchQuery, mode: SearchHistoryMode, result: SearchResult,
                       owner_id: Optional[str] = None) -> None:
        """
        Keeps the hits exactly as shown (for verified search, what survived the scrubber). History is a
        convenience: a failure to record it is logged and never costs the user the search they just ran.
        """
        if self._search_history_api is None:
            return
        try:
            self._search_history_api.record(
                query=query.prompt,
                mode=mode,
                result_limit=query.limit,
                chunk_ids=[chunk.chunk_id for chunk in result.results],
                scores=[chunk.relevance_score for chunk in result.results],
                execution_time_ms=float(result.execution_time_ms),
                owner_id=owner_id,
            )
        except Exception as e:
            logger.warning(f"Could not record the search '{query.prompt}' in history: {e}")

    def chat(self, query: SearchQuery, session_id: Optional[uuid.UUID] = None,
             owner_id: Optional[str] = None) -> QAResponse:
        """
        Without a session_id, a standalone question. With one, a turn of that conversation: the answer model sees
        the earlier turns (chat and Reasoned Answer alike) and their evidence, and this turn is recorded.
        `owner_id` (the hosted API) scopes the conversation to the user asking.
        """
        with self._live_call():
            return self._chat(query, session_id, owner_id)

    def _chat(self, query: SearchQuery, session_id: Optional[uuid.UUID], owner_id: Optional[str]) -> QAResponse:
        if session_id is not None:
            self._require_conversation_support()

        try:
            search_id = uuid.uuid4()
            if session_id is None:
                result = self._live_qa_pipeline.execute_chat(search_id, query)
                self._check_live_cancelled("Chat")
                self._resolve_citation_paths(result)
                return result

            turns = self._session_memory_api.get_history(session_id, owner_id=owner_id)
            history = self._load_history(turns)
            chat_result = self._live_qa_pipeline.execute_conversation_chat(
                search_id, query, history, self._session_memory_api.format_prior_context(turns)
            )
            self._check_live_cancelled("Chat")
            self._session_memory_api.record_turn(
                session_id, query.prompt, chat_result.qa_response.generated_answer,
                mode=SessionTurnMode.CHAT,
                standalone_query=chat_result.standalone_query,
                evidence_chunk_ids=chat_result.new_chunk_ids,
                first_doc_number=history.next_doc_number,
                owner_id=owner_id
            )
            self._resolve_citation_paths(chat_result.qa_response)
            return chat_result.qa_response
        except Exception as e:
            raise self._live_failure(e, f"Chat QA Generation [{query.prompt}]")

    def chat_reasoned(self, session_id: uuid.UUID, query: SearchQuery,
                      owner_id: Optional[str] = None) -> ReasonedChatResponse:
        with self._live_call():
            return self._chat_reasoned(session_id, query, owner_id)

    def _chat_reasoned(self, session_id: uuid.UUID, query: SearchQuery,
                       owner_id: Optional[str]) -> ReasonedChatResponse:
        if self._live_reasoning_pipeline is None:
            raise EngineOfflineError("Reasoned Answer is not wired into this engine instance.")
        self._require_conversation_support()

        try:
            search_id = uuid.uuid4()
            turns = self._session_memory_api.get_history(session_id, owner_id=owner_id)
            history = self._load_history(turns)
            result = self._live_reasoning_pipeline.execute_reasoning(
                search_id, query,
                prior_session_context=self._session_memory_api.format_prior_context(turns),
                seed_chunks=history_chunks_newest_first(history)
            )
            self._check_live_cancelled("Reasoned Answer")

            if result.qa_response is not None:
                self._resolve_citation_paths(result.qa_response)
                answer_text = result.qa_response.generated_answer
            else:
                answer_text = f"[Clarification requested] {result.clarification_question}"

            # Seeded chunks keep the numbers earlier turns gave them; only chunks new to the conversation are numbered
            shown = {n.chunk.chunk_id for turn in history.turns for n in turn.evidence}
            self._session_memory_api.record_turn(
                session_id, query.prompt, answer_text,
                mode=SessionTurnMode.REASONING,
                standalone_query=result.standalone_query,
                evidence_chunk_ids=[c for c in result.evidence_chunk_ids if c not in shown],
                first_doc_number=history.next_doc_number,
                owner_id=owner_id
            )

            return result
        except Exception as e:
            raise self._live_failure(e, f"Reasoned Answer [{query.prompt}]")

    # ==========================================
    # DEEP RESEARCH REPORT MODE
    # ==========================================

    def _prepare_for_research(self, report_id: uuid.UUID) -> CancellationToken:
        """
        Locks the engine for a report run and registers its cancellation token.

        Mirrors `_prepare_for_ingestion`: a report holds the GPU for tens of minutes, so live calls are
        rejected with a clear reason rather than silently queueing behind it or fighting it for VRAM.
        """
        if self._concurrent:
            # Reports run beside live calls and each other, up to the cap; the models are shared, never swapped
            with self._state_lock:
                if self._state == EngineState.OFFLINE:
                    raise EngineOfflineError("Cannot run a research report: Engine is offline.")
                if report_id in self._research_cancels:
                    raise EngineBusyError("This report is already running.")
                if len(self._research_cancels) >= self._report_cap:
                    raise EngineBusyError(
                        f"{self._report_cap} research report(s) are already running. Try again when one finishes."
                    )
                token = CancellationToken()
                self._research_cancels[report_id] = token
            return token

        with self._state_lock:
            if self._state == EngineState.OFFLINE:
                raise EngineOfflineError("Cannot run a research report: Engine is offline.")
            if self._state == EngineState.INGESTING:
                raise EngineBusyError("Cannot run a research report: hardware is locked for batch ingestion.")
            if self._state == EngineState.RESEARCHING:
                raise EngineBusyError("Cannot run a research report: another report is already running.")
            self._state = EngineState.RESEARCHING
            token = CancellationToken()
            self._research_cancels[report_id] = token

        logger.info(f"Locking Engine for Deep Research Report {report_id}...")
        try:
            self._force_aggressive_garbage_collection()
        except Exception as e:
            self._cleanup_after_research(report_id)
            raise map_engine_error(e, context="VRAM Eviction for Research")
        return token

    def _cleanup_after_research(self, report_id: uuid.UUID) -> None:
        """Unlocks the engine and drops the run's token, whatever happened."""
        if self._concurrent:
            with self._state_lock:
                self._research_cancels.pop(report_id, None)
            return
        try:
            logger.info("Research report finished. Purging pipeline artifacts from VRAM...")
            self._async_service.release_all()
            self._force_aggressive_garbage_collection()
        except Exception as e:
            logger.error(f"Failed to cleanly purge VRAM: {e}")
        finally:
            with self._state_lock:
                self._research_cancels.pop(report_id, None)
                self._state = EngineState.ONLINE

    def _require_research_support(self) -> None:
        if self._research_report_pipeline is None or self._report_api is None:
            raise EngineOfflineError("Deep Research Report mode is not wired into this engine instance.")

    def propose_research_plan(
            self,
            topic: str,
            session_id: Optional[uuid.UUID] = None,
            source_id_filter: Optional[uuid.UUID] = None,
            owner_id: Optional[str] = None
    ) -> ResearchPlanProposal:
        """
        Scopes a report: searches the corpus once, proposes an outline, and stops for approval.

        Short enough to run as an ordinary live call (about a minute, two model loads). The long run is a
        separate call on purpose -- a misread topic is cheap to fix here and expensive to fix later.
        """
        with self._live_call():
            return self._propose_research_plan(topic, session_id, source_id_filter, owner_id)

    def _propose_research_plan(self, topic: str, session_id: Optional[uuid.UUID],
                               source_id_filter: Optional[uuid.UUID],
                               owner_id: Optional[str]) -> ResearchPlanProposal:
        self._require_research_support()

        try:
            report = self._research_report_pipeline.propose_plan(topic, session_id, source_id_filter)
            if self._live_cancelled():
                # Scoping finished during its last step: the outline exists but nobody wants it. Marked
                # cancelled rather than left awaiting an approval that will never come.
                self._report_api.set_status(report.id, ReportStatus.CANCELLED)
                raise LiveCallCancelled("Proposing a research plan was cancelled.")
            if owner_id is not None:
                self._report_api.set_owner(report.id, owner_id)
            expected_job_count, estimated_minutes = self.plan_cost(report.plan)
            return ResearchPlanProposal(
                report_id=report.id,
                plan=report.plan,
                corpus=report.corpus or CorpusDigest(indexed_source_count=report.indexed_source_count,
                                                    indexed_chunk_count=0),
                expected_job_count=expected_job_count,
                estimated_minutes=estimated_minutes,
            )
        except Exception as e:
            raise self._live_failure(e, f"Proposing a research plan for [{topic}]")

    @classmethod
    def plan_cost(cls, plan: ResearchPlan) -> Tuple[int, int]:
        """
        (expected_job_count, estimated_minutes) for a plan, fresh or reopened from history.

        The caller needs a denominator up front: unlike ingestion, a report knows how much work it is about
        to do. Counted against the job types the report view actually ticks on -- per round, one batched
        search plus ONE RERANK JOB PER SUB-QUESTION plus one outline pass, then one job per section and one
        summary. The rerank fan-out was the term missing once: with 12 sub-questions the bar reached 100% at
        the outline pass and sat there through all eight section writes, the slowest part of the run.
        Exhaustive mode's round ceiling is used, so the bar can still only finish early.
        """
        sub_questions = len(plan.sub_questions)
        sections = len(plan.sections)
        expected_job_count = settings.REPORT_MAX_GATHER_ROUNDS * (2 + sub_questions) + sections + 1
        return expected_job_count, cls._estimate_minutes(sections, sub_questions)

    @staticmethod
    def _estimate_minutes(sections: int, sub_questions: int) -> int:
        """
        A rough wall-clock estimate for the UI, from measured shapes on a 3060: gathering is dominated by
        the model loads and the reranker, each section by its prefill plus about 1600 generated tokens.
        Deliberately coarse -- it exists so a person can decide whether to start, not to be accurate.
        """
        rounds = max(1, settings.REPORT_MAX_GATHER_ROUNDS)
        # A section's citation audit (~2 minutes with its quotes) roughly doubles its cost; the summary has one too
        per_section, audit_summary = (5, 2) if settings.REPORT_CITATION_AUDIT else (3, 0)
        return max(5, (4 + (sub_questions // 4)) * rounds + (sections * per_section) + audit_summary)

    def execute_iterative_research_report(self, report_id: uuid.UUID, approved_plan: ResearchPlan) -> Report:
        """
        Exhaustive mode: the same run, but gathering repeats while sections come back unsupported.

        Takes the GPU exclusively exactly as the deep mode does; cancel it the same way. Costs one
        embedder load, one reranker load and one report-model load per extra round, and stops early as
        soon as a round turns up nothing new.
        """
        self._require_research_support()
        token = self._prepare_for_research(report_id)

        try:
            return self._research_report_pipeline.execute_iterative_report(report_id, approved_plan, token)
        except Exception as e:
            raise map_engine_error(e, context=f"Running exhaustive research report [{report_id}]")
        finally:
            self._cleanup_after_research(report_id)

    def execute_research_report(self, report_id: uuid.UUID, approved_plan: ResearchPlan) -> Report:
        """
        The long run. Holds the GPU exclusively; cancel it from another thread with
        `cancel_research_report`, which returns a partial, resumable report rather than raising.
        """
        self._require_research_support()
        token = self._prepare_for_research(report_id)

        try:
            return self._research_report_pipeline.execute_report(report_id, approved_plan, token)
        except Exception as e:
            raise map_engine_error(e, context=f"Running research report [{report_id}]")
        finally:
            self._cleanup_after_research(report_id)

    def resume_research_report(self, report_id: uuid.UUID) -> Report:
        """Writes the sections a cancelled or failed run left pending. Loads no retrieval model."""
        self._require_research_support()
        token = self._prepare_for_research(report_id)

        try:
            return self._research_report_pipeline.resume_report(report_id, token)
        except Exception as e:
            raise map_engine_error(e, context=f"Resuming research report [{report_id}]")
        finally:
            self._cleanup_after_research(report_id)

    def cancel_research_report(self, report_id: uuid.UUID) -> bool:
        """
        Signals a running report to stop, and says whether one was actually running.

        Safe to call from any thread -- it only sets an Event -- which is the point: the thread running the
        report is busy inside a blocking generation call and cannot be asked politely any other way.

        The run stops at the next section boundary, so up to about ninety seconds may pass before it does.
        Everything written by then is kept and the report stays resumable.
        """
        with self._state_lock:
            token = self._research_cancels.get(report_id)

        if token is None:
            logger.info(f"Cancel requested for report {report_id}, which is not currently running.")
            return False

        logger.info(f"Cancelling research report {report_id} after the section in flight.")
        token.cancel()
        return True

    def get_report(self, report_id: uuid.UUID, owner_id: Optional[str] = None) -> Optional[Report]:
        """A stored report, whatever its state (None if it is `owner_id`'s to see). No model, no engine lock."""
        self._require_research_support()
        try:
            return self._report_api.get_report(report_id, owner_id=owner_id)
        except Exception as e:
            raise map_engine_error(e, context=f"Loading research report [{report_id}]")

    def rename_research_report(self, report_id: uuid.UUID, title: str,
                               owner_id: Optional[str] = None) -> Optional[Report]:
        """
        Gives a report a new title; "" shows it by its request again. Database and the report's file only, so it is
        allowed while ingestion or a report holds the GPU. None if there is no such report (or not `owner_id`'s).
        """
        self._require_research_support()
        try:
            if owner_id is not None and self._report_api.get_report(report_id, owner_id=owner_id) is None:
                return None
            return self._report_api.rename_report(report_id, title)
        except Exception as e:
            raise map_engine_error(e, context=f"Renaming research report [{report_id}]")

    def list_reports(self, session_id: Optional[uuid.UUID] = None, limit: int = 50,
                     owner_id: Optional[str] = None) -> List[ReportSummary]:
        """Stored reports, newest first, optionally scoped to one conversation (and to one user's, hosted)."""
        self._require_research_support()
        try:
            return self._report_api.list_reports(session_id, limit, owner_id=owner_id)
        except Exception as e:
            raise map_engine_error(e, context="Listing research reports")

    # ==========================================
    # READ-SIDE ACCESS (for a UI)
    # ==========================================

    def get_chunks(self, chunk_ids: List[uuid.UUID]) -> List[RetrievedChunk]:
        """
        The verbatim text behind a set of chunk ids, with clip paths resolved.

        A QACitation carries ids and timestamps but no text, so a UI that wants to show the cited
        excerpt beside its clip has to read the chunks back. This is a plain indexed read: no
        model is loaded and no VRAM is budgeted.

        Duplicate ids are collapsed and ids that no longer exist are skipped upstream, so the
        result may be shorter than the request and is not positionally aligned with it.

        Allowed while ingestion or a report holds the GPU: it touches only the database, and it is how
        history and evidence stay readable during a run that lasts hours.
        """
        self._require_started()
        # _retrieval_api is optional on __init__; guard it directly rather than reusing
        # _require_conversation_support(), which also demands session memory and would reject
        # this read for the wrong reason.
        if self._retrieval_api is None:
            raise EngineOfflineError("Retrieval is not wired into this engine instance.")

        try:
            chunks = self._retrieval_api.get_chunks(list(chunk_ids))
        except Exception as e:
            raise map_engine_error(e, context="Fetching chunks by id")

        # get_chunks does not resolve physical paths the way a search result does.
        for chunk in chunks:
            try:
                path = self._physical_path(chunk.extracted_file_id, chunk.source_id)
                if path:
                    object.__setattr__(chunk, 'physical_path', path)
            except Exception as e:
                logger.warning(f"Failed to resolve physical path for chunk {chunk.chunk_id}: {e}")
        return chunks

    def compact_storage(self, dry_run: bool = False) -> StorageCompactionReport:
        """
        Brings what is already indexed in line with the storage settings, as ingestion now leaves new recordings:
        their clips go (VIDEO_CLIPS_ENABLED=False), their WAVs go (KEEP_EXTRACTED_AUDIO=False) and their originals
        become compact copies (COMPACT_MEDIA_ORIGINALS). Holds the engine like an ingestion, so it never runs
        beside one. `dry_run` measures what would be freed and changes nothing.
        """
        if self._storage_compaction_phase is None or self._clip_extractor_api is None or self._retrieval_api is None:
            raise EngineError("Storage compaction is not wired into this engine.")
        self._prepare_for_ingestion()
        totals: Dict[str, int] = {}
        errors: Dict[str, str] = {}
        checked = 0

        def add(key: str, value: int) -> None:
            totals[key] = totals.get(key, 0) + value

        try:
            for indexed in self._retrieval_api.list_indexed_sources():
                checked += 1
                try:
                    if not settings.VIDEO_CLIPS_ENABLED:
                        add("clips", self._clip_extractor_api.discard_clips(indexed.source_id, dry_run=dry_run))
                    summary = self._storage_compaction_phase.compact_source(indexed.source_id, dry_run=dry_run)
                    add("audio", summary.get("audio_bytes_freed", 0))
                    status = summary.get("original")
                    if status == CompactionStatus.REPLACED.value:
                        add("replaced", 1)
                        add("original_saved", summary.get("original_bytes_saved", 0))
                    elif status == CompactionStatus.PENDING.value:
                        add("pending", 1)
                        add("pending_bytes", summary.get("original_bytes", 0))
                except Exception as e:
                    logger.error(f"Compacting {indexed.name} failed: {e}")
                    errors[indexed.name] = str(e)
        except Exception as e:
            raise map_engine_error(e, context="Compacting storage")
        finally:
            self._cleanup_after_ingestion()

        return StorageCompactionReport(
            dry_run=dry_run, sources_checked=checked, clip_bytes=totals.get("clips", 0),
            audio_bytes=totals.get("audio", 0), originals_replaced=totals.get("replaced", 0),
            original_bytes_saved=totals.get("original_saved", 0), originals_to_compact=totals.get("pending", 0),
            original_bytes_to_compact=totals.get("pending_bytes", 0), errors=errors,
        )

    def list_sources(self) -> List[Source]:
        """Everything ingested into the vault, newest first, each with its file row attached."""
        if self._state == EngineState.OFFLINE:
            raise EngineOfflineError("Engine is offline.")
        try:
            return self._storage_api.list_sources()
        except Exception as e:
            raise map_engine_error(e, context="Listing ingested sources")

    # ---------- source profiles ----------

    def list_source_profiles(self) -> List[ProfiledSource]:
        self._require_started()
        self._require_source_profiles()
        try:
            return self._source_profile_api.list_indexed()
        except Exception as e:
            raise map_engine_error(e, context="Listing source profiles")

    def edit_source_profile(self, source_id: uuid.UUID, title: str, topic: str = "") -> SourceProfile:
        self._require_source_profiles()
        with self._live_call():
            try:
                profile = self._source_profile_api.edit(source_id, title, topic)
                if self._rag_storage_service is not None:
                    self._rag_storage_service.refresh_source_line(source_id)
                return profile
            except Exception as e:
                self._release_models_after_failure()
                raise map_engine_error(e, context=f"Editing the profile of source [{source_id}]")

    # ---------- history (database only: no model, no engine lock, allowed mid-ingestion) ----------

    def list_conversations(self, limit: int = 200, owner_id: Optional[str] = None) -> List[SessionSummary]:
        """Chat conversations, most recently active first."""
        self._require_started()
        self._require_session_memory()
        try:
            return self._session_memory_api.list_sessions(limit, owner_id=owner_id)
        except Exception as e:
            raise map_engine_error(e, context="Listing conversations")

    def get_conversation(self, session_id: uuid.UUID, owner_id: Optional[str] = None) -> List[SessionTurn]:
        """Every turn of a conversation, oldest first, with the evidence ids each turn showed first."""
        self._require_started()
        self._require_session_memory()
        try:
            return self._session_memory_api.get_all_turns(session_id, owner_id=owner_id)
        except Exception as e:
            raise map_engine_error(e, context=f"Loading conversation [{session_id}]")

    def delete_conversation(self, session_id: uuid.UUID, owner_id: Optional[str] = None) -> int:
        """Forgets a conversation's turns. Reports started from it are kept."""
        self._require_started()
        self._require_session_memory()
        try:
            return self._session_memory_api.delete_session(session_id, owner_id=owner_id)
        except Exception as e:
            raise map_engine_error(e, context=f"Deleting conversation [{session_id}]")

    def list_searches(self, limit: int = 200, owner_id: Optional[str] = None) -> List[SearchRecordSummary]:
        """Past standard and verified searches, newest first."""
        self._require_started()
        self._require_search_history()
        try:
            return self._search_history_api.list(limit, owner_id=owner_id)
        except Exception as e:
            raise map_engine_error(e, context="Listing past searches")

    def get_search(self, record_id: uuid.UUID, owner_id: Optional[str] = None) -> Optional[SearchRecord]:
        """A past search with its ranked chunk ids; hydrate them with get_chunks."""
        self._require_started()
        self._require_search_history()
        try:
            return self._search_history_api.get(record_id, owner_id=owner_id)
        except Exception as e:
            raise map_engine_error(e, context=f"Loading past search [{record_id}]")

    def delete_search(self, record_id: uuid.UUID, owner_id: Optional[str] = None) -> bool:
        self._require_started()
        self._require_search_history()
        try:
            return self._search_history_api.delete(record_id, owner_id=owner_id)
        except Exception as e:
            raise map_engine_error(e, context=f"Deleting past search [{record_id}]")

    def _require_started(self) -> None:
        if self._state == EngineState.OFFLINE:
            raise EngineOfflineError("Engine is offline.")

    def _require_source_profiles(self) -> None:
        if self._source_profile_api is None:
            raise EngineOfflineError("Source profiles are not configured for this engine.")

    def _require_session_memory(self) -> None:
        if self._session_memory_api is None:
            raise EngineOfflineError("Conversation memory is not wired into this engine instance.")

    def _require_search_history(self) -> None:
        if self._search_history_api is None:
            raise EngineOfflineError("Search history is not wired into this engine instance.")

    def _require_conversation_support(self) -> None:
        if self._session_memory_api is None or self._retrieval_api is None:
            raise EngineOfflineError("Conversation memory is not wired into this engine instance.")

    def _load_history(self, turns) -> ConversationHistory:
        return build_conversation_history(turns, self._retrieval_api.get_chunks)

    def _release_models_after_failure(self) -> None:
        """A failed live call must not leave a model resident for the next request to wait on."""
        if self._concurrent:
            # Every live model is pinned or external; releasing "all" would only race the other requests
            return
        try:
            self._async_service.release_all()
        except Exception as e:
            logger.error(f"Failed to release models after live inference failure: {e}")

    def _enforce_online_state(self) -> None:
        with self._state_lock:
            if self._state == EngineState.OFFLINE:
                raise EngineOfflineError("Engine is offline.")
            if self._concurrent:
                return
            if self._state == EngineState.INGESTING:
                raise EngineBusyError("Hardware is locked for batch ingestion. Inference paused.")
            if self._state == EngineState.RESEARCHING:
                raise EngineBusyError(
                    "Hardware is locked by a Deep Research Report run. Chat and search resume when it "
                    "finishes, or when you stop it."
                )

    def _physical_path(self, extracted_file_id: Optional[uuid.UUID], source_id: uuid.UUID) -> Optional[str]:
        """The chunk's extracted clip if there is one, otherwise the ingested source file (e.g. audio-only)."""
        if extracted_file_id:
            return str(self._storage_api.get_file_path(extracted_file_id))
        source = self._storage_api.get_source(source_id)
        return str(source.file.file_path) if source and source.file else None

    def _resolve_physical_paths(self, search_result: SearchResult) -> None:
        """Hydrates chunks with physical file paths before sending to the UI."""
        for chunk in search_result.results:
            try:
                path = self._physical_path(chunk.extracted_file_id, chunk.source_id)
                if path:
                    object.__setattr__(chunk, 'physical_path', path)
            except Exception as e:
                logger.warning(f"Failed to resolve physical path for chunk {chunk.chunk_id}: {e}")

    def _resolve_citation_paths(self, response: QAResponse) -> None:
        """Hydrates citations with the same clip (or source) paths a search result gets, before sending to the UI."""
        for citation in response.citations:
            try:
                path = self._physical_path(citation.extracted_file_id, citation.source_id)
                if path:
                    object.__setattr__(citation, 'physical_path', path)
            except Exception as e:
                logger.warning(f"Failed to resolve physical path for citation {citation.chunk_id}: {e}")

    # ==========================================
    # UTILITIES & CLI
    # ==========================================

    @staticmethod
    def _aggregate_metrics(
            pipeline_results: Dict[PipelinePhase, PhaseBatchResult],
            error_dict: Dict[str, str],
            metrics_dict: Dict[str, int]
    ) -> None:
        if not pipeline_results: return

        if PipelinePhase.SCAN in pipeline_results:
            metrics_dict["scanned"] += pipeline_results[PipelinePhase.SCAN].successful_count
        if PipelinePhase.RAG_INDEXING in pipeline_results:
            rag_res = pipeline_results[PipelinePhase.RAG_INDEXING]
            metrics_dict["success"] += rag_res.successful_count
            metrics_dict["failed"] += rag_res.failed_count
            for item in rag_res.items:
                if getattr(item, "success", False):
                    metrics_dict["vectors"] += getattr(item, "dense_vectors_saved", 0)
        if PipelinePhase.CLIP_EXTRACTION in pipeline_results:
            clip_res = pipeline_results[PipelinePhase.CLIP_EXTRACTION]
            for item in clip_res.items:
                if getattr(item, "success", False):
                    metrics_dict["clips"] += getattr(item, "extracted_clips_count", 0)

        if PipelinePhase.STORAGE_COMPACTION in pipeline_results:
            for item in pipeline_results[PipelinePhase.STORAGE_COMPACTION].items:
                if getattr(item, "success", False):
                    metrics_dict["storage_saved"] = metrics_dict.get("storage_saved", 0) + item.bytes_saved

        if PipelinePhase.DOCUMENT_CONVERSION in pipeline_results:
            for item in pipeline_results[PipelinePhase.DOCUMENT_CONVERSION].items:
                if not getattr(item, "success", False):
                    continue
                for key, field in (("pages", "pages_total"), ("pages_ocr", "pages_ocr"),
                                   ("pages_ocr_incomplete", "pages_ocr_incomplete"),
                                   ("pages_unreadable", "pages_unreadable")):
                    metrics_dict[key] = metrics_dict.get(key, 0) + getattr(item, field, 0)
                # Not a failure -- the document is indexed -- but text is missing from it, and a person relying
                # on the index has to know which file to check by hand
                if item.pages_ocr_incomplete or item.pages_unreadable:
                    error_dict[f"document_pages_{item.source_id}"] = (
                        f"Source {item.source_id}: {item.pages_unreadable} scanned page(s) could not be read and "
                        f"are not indexed; {item.pages_ocr_incomplete} page(s) lost lines to OCR."
                    )

        if PipelinePhase.IMAGE_DESCRIPTION in pipeline_results:
            for item in pipeline_results[PipelinePhase.IMAGE_DESCRIPTION].items:
                if not getattr(item, "success", False):
                    continue
                metrics_dict["images"] = metrics_dict.get("images", 0) + 1
                if not item.ocr_checked:
                    metrics_dict["images_unverified"] = metrics_dict.get("images_unverified", 0) + 1
                dropped = item.text_items_dropped
                metrics_dict["image_items_dropped"] = metrics_dict.get("image_items_dropped", 0) + dropped
                withheld = item.ocr_lines_withheld
                metrics_dict["image_ocr_withheld"] = metrics_dict.get("image_ocr_withheld", 0) + withheld
                # Not a failure -- the image is indexed -- but some of its text is not, and a person relying on the
                # index should know it was left out rather than trusted. Only what actually happened is listed.
                gaps = []
                if dropped:
                    gaps.append(f"{dropped} text item(s) the vision model read were not found by OCR")
                if withheld:
                    gaps.append(f"{withheld} line(s) OCR read with low confidence were not confirmed by the vision "
                                f"model (handwriting?)")
                if item.ocr_incomplete:
                    gaps.append("OCR detected lines it could not read")
                if gaps:
                    error_dict[f"image_text_{item.source_id}"] = (
                        f"Source {item.source_id}: " + "; ".join(gaps) + ". That text is not indexed."
                    )

        for phase, result in pipeline_results.items():
            # A recording whose compaction failed is still indexed, with its files kept as they were (and logged):
            # nothing a person reading "files that were not added" should be told about
            if phase is PipelinePhase.STORAGE_COMPACTION:
                continue
            if result.status in [PhaseStatus.FAILED, PhaseStatus.PARTIAL_SUCCESS]:
                for idx, err_str in enumerate(result.errors):
                    error_dict[f"{phase.value}_error_{idx}"] = err_str

    @staticmethod
    def _build_report(target_path: str, metrics: dict, errors: dict, duration: float) -> IngestionReport:
        return IngestionReport(
            target_path=target_path, total_files_scanned=metrics["scanned"],
            successful_ingestions=metrics["success"], failed_ingestions=metrics["failed"],
            errors=errors, total_duration_seconds=round(duration, 2),
            vectors_created=metrics["vectors"], clips_extracted=metrics["clips"],
            pages_converted=metrics.get("pages", 0), pages_ocr=metrics.get("pages_ocr", 0),
            pages_ocr_incomplete=metrics.get("pages_ocr_incomplete", 0),
            pages_unreadable=metrics.get("pages_unreadable", 0),
            images_described=metrics.get("images", 0),
            images_text_unverified=metrics.get("images_unverified", 0),
            image_text_items_dropped=metrics.get("image_items_dropped", 0),
            image_ocr_lines_withheld=metrics.get("image_ocr_withheld", 0),
            storage_bytes_saved=metrics.get("storage_saved", 0)
        )
