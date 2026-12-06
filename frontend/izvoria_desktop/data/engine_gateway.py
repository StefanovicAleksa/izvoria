# Canvas: desktop_engine_gateway_v1
# Path: frontend/izvoria_desktop/data/engine_gateway.py

"""
The only module in the desktop app that imports `app.*`.

Everything above this file speaks in frozen dataclasses from izvoria_desktop.domain; everything
below it is the appliance. That boundary is what lets the UI run and be tested against
StubEngineGateway with no GPU, database or model weights present.

The engine imports are deliberately deferred into `boot()` rather than done at module import:
importing `app.*` pulls in torch and CUDA (seconds, hundreds of MB) and reads
`os.environ["ENV"]` at `app.core.config` import time. Deferring keeps `--stub` startup instant
and keeps a mis-set ENV from being baked in before main.py can fix it.
"""

import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from izvoria_desktop.domain.entities import (
    ChatMessage,
    ConversationRef,
    Evidence,
    GlossaryOption,
    IngestBatchSpec,
    IngestionSummary,
    LanguageOption,
    LibrarySource,
    MathFormula,
    ProgressTick,
    ReasoningStep,
    ReportDocument,
    ReportOutlineDraft,
    ReportPlanDraft,
    ReportRef,
    SearchHit,
    SearchOutcome,
    SearchRecordRef,
)
from izvoria_desktop.domain.enums import (
    ChatMode,
    IngestMode,
    JobProgressState,
    MediaKind,
    MessageRole,
    ReportMode,
    ReportRunStatus,
    SearchMode,
    TurnOutcome,
)
from izvoria_desktop.data.glossary_catalog import GlossaryCatalog, GlossaryImportError
from izvoria_desktop.domain.interfaces import IEngineGateway
from izvoria_desktop.exceptions.gateway import ApplianceOfflineError, InvalidRequestError
from izvoria_desktop.utils.error_mapper import map_engine_error
from izvoria_desktop.utils.i18n import tr

logger = logging.getLogger(__name__)

# A canonical tag, after normalize_citation_tags has split groups like "[Doc 1, 3]".
_DOC_TAG = re.compile(r"\[Doc (\d+)\]")

# Populated by _import_engine(); module-level so the cost is paid once per process.
_engine_modules: Dict[str, Any] = {}


def _import_engine() -> Dict[str, Any]:
    """Imports the engine on first use and caches the handful of symbols the gateway needs."""
    if _engine_modules:
        return _engine_modules

    from app.engine.service.bootstrap import IzvoriaBootstrapper
    from app.features.rag_retrieval.domain.entities import SearchQuery
    from app.features.qa_generation.utils.citation_parser import normalize_citation_tags
    from app.features.deep_research_report.domain.entities import OutlineSection, SubQuestion
    from app.features.deep_research_report.utils import markdown_renderer
    from app.core.anchors.utils.formatting import format_location
    from app.features.storage.domain.entities import SourceType
    from app.features.domain_adaptation.domain.entities import GlossaryChoice
    from app.features.report_export.service.report_export_api import ReportExportAPI
    from app.features.report_export.utils import math_render, math_text

    _engine_modules.update(
        SourceType=SourceType,
        GlossaryChoice=GlossaryChoice,
        ReportExportAPI=ReportExportAPI,
        math_render=math_render,
        math_text=math_text,
        bootstrapper=IzvoriaBootstrapper,
        SearchQuery=SearchQuery,
        normalize_citation_tags=normalize_citation_tags,
        # Report mode: rebuilding an edited plan needs the engine's own entities, and rendering needs
        # the renderer's link mode. Every symbol used anywhere in this file must be registered here --
        # a missing one only fails at call time, with a KeyError the error mapper cannot name.
        OutlineSection=OutlineSection,
        SubQuestion=SubQuestion,
        markdown_renderer=markdown_renderer,
        format_location=format_location,
    )
    return _engine_modules


class IzvoriaEngineGateway(IEngineGateway):
    """
    Drives IzvoriaEngine in-process. Every method is called from the single engine worker thread;
    none of them is safe to call concurrently, which is exactly how the bridge uses them.
    """

    def __init__(self) -> None:
        self._engine = None
        self._progress: Optional[Callable[[ProgressTick], None]] = None
        self._glossaries: Optional[GlossaryCatalog] = None

    # ---------- lifecycle ----------

    def boot(self) -> None:
        modules = _import_engine()
        try:
            self._engine = modules["bootstrapper"].build(progress_listener=self._on_job_progress)
            self._engine.start()
        except Exception as exc:
            raise map_engine_error(exc, context="Starting the appliance")

    def shutdown(self) -> None:
        if self._engine is None:
            return
        try:
            self._engine.stop()
        except Exception as exc:
            # Shutdown failures must not prevent the window from closing; log and move on.
            logger.error(f"Engine shutdown failed: {exc}")
        finally:
            self._engine = None

    # ---------- language ----------

    def languages(self) -> List[LanguageOption]:
        from app.core.language.service.language_api import get_supported_language_packs
        return [LanguageOption(code=pack.code, name=pack.native_name) for pack in get_supported_language_packs()]

    def active_language(self) -> str:
        from app.core.config import settings
        return settings.APPLIANCE_LANGUAGE

    def switch_language(self, code: str) -> None:
        if self._engine is not None and code == self.active_language():
            return
        modules = _import_engine()
        try:
            self._engine = modules["bootstrapper"].switch_language(
                self._engine, code, progress_listener=self._on_job_progress
            )
        except Exception as exc:
            # Refused while busy, the engine is untouched. Otherwise it was already stopped: bring one back up
            # in the language settings were returned to, so the user is left with a working appliance.
            if self._engine is None or self._engine.get_state().value in ("offline", "error"):
                self._engine = None
                try:
                    self.boot()
                except Exception as boot_exc:
                    logger.error(f"Could not restart after a failed language switch: {boot_exc}")
            raise map_engine_error(exc, context=f"Switching to '{code}'")

    def is_ingesting(self) -> bool:
        if self._engine is None:
            return False
        try:
            return self._engine.get_state().value == "ingesting"
        except Exception:
            return False

    def set_progress_listener(self, listener: Optional[Callable[..., None]]) -> None:
        self._progress = listener

    # ---------- live inference ----------

    def chat(self, prompt: str, session_id: uuid.UUID, mode: ChatMode, limit: int) -> ChatMessage:
        engine = self._require_engine()
        modules = _import_engine()
        try:
            query = modules["SearchQuery"](prompt=prompt, limit=limit)
            if mode is ChatMode.REASONING:
                return self._map_reasoned(engine.chat_reasoned(session_id, query))
            response = engine.chat(query, session_id=session_id)
            return self._map_qa_response(response)
        except Exception as exc:
            raise map_engine_error(exc, context="Chat")

    def search(self, prompt: str, mode: SearchMode, limit: int) -> SearchOutcome:
        engine = self._require_engine()
        modules = _import_engine()
        try:
            query = modules["SearchQuery"](prompt=prompt, limit=limit)
            result = (
                engine.search_verified(query)
                if mode is SearchMode.VERIFIED
                else engine.search_standard(query)
            )
            hits = tuple(
                self._map_hit(rank, chunk)
                for rank, chunk in enumerate(result.results, start=1)
            )
            return SearchOutcome(
                query=result.query,
                hits=hits,
                execution_time_ms=result.execution_time_ms,
                mode=mode,
            )
        except Exception as exc:
            raise map_engine_error(exc, context=f"{mode.value.capitalize()} search")

    # ==========================================
    # RESEARCH REPORTS
    # ==========================================

    def propose_report_plan(self, topic: str, mode: ReportMode) -> ReportPlanDraft:
        engine = self._require_engine()
        try:
            proposal = engine.propose_research_plan(topic)
            return self._plan_draft(
                proposal.report_id, proposal.plan,
                indexed_source_count=proposal.corpus.indexed_source_count,
                indexed_chunk_count=proposal.corpus.indexed_chunk_count,
                expected_job_count=proposal.expected_job_count,
                estimated_minutes=proposal.estimated_minutes,
            )
        except Exception as exc:
            raise map_engine_error(exc, context="Planning a research report")

    def run_report(self, plan: ReportPlanDraft, mode: ReportMode) -> ReportDocument:
        engine = self._require_engine()
        try:
            stored = engine.get_report(plan.report_id)
            if stored is None:
                raise InvalidRequestError(tr("That research plan is no longer available; scope it again."))

            approved = self._apply_edits(stored.plan, plan)
            if mode is ReportMode.EXHAUSTIVE:
                report = engine.execute_iterative_research_report(plan.report_id, approved)
            else:
                report = engine.execute_research_report(plan.report_id, approved)
            return self._map_report(report)
        except Exception as exc:
            raise map_engine_error(exc, context="Running a research report")

    def request_report_cancel(self, report_id: uuid.UUID) -> bool:
        """
        Called on the GUI thread, bypassing the worker on purpose -- see IEngineGateway.

        Never raises: a Stop button that throws while the run keeps going is worse than one that
        reports it could not stop.
        """
        if self._engine is None:
            return False
        try:
            return bool(self._engine.cancel_research_report(report_id))
        except Exception as exc:
            logger.error(f"Could not cancel report {report_id}: {exc}")
            return False

    def request_live_cancel(self) -> bool:
        """
        Called on the GUI thread, bypassing the worker on purpose -- see IEngineGateway. Never raises, like
        request_report_cancel.
        """
        if self._engine is None:
            return False
        try:
            return bool(self._engine.cancel_live())
        except Exception as exc:
            logger.error(f"Could not cancel the request in progress: {exc}")
            return False

    def resume_report(self, report_id: uuid.UUID) -> ReportDocument:
        engine = self._require_engine()
        try:
            stored = engine.get_report(report_id)
        except Exception as exc:
            raise map_engine_error(exc, context="Resuming a research report")
        if stored is not None and stored.language:
            # The remaining sections are written in the language the rest of the report is in
            self.switch_language(stored.language)
            engine = self._require_engine()
        try:
            return self._map_report(engine.resume_research_report(report_id))
        except Exception as exc:
            raise map_engine_error(exc, context="Resuming a research report")

    # ==========================================
    # HISTORY (reader thread: database only)
    # ==========================================

    def list_conversations(self) -> List[ConversationRef]:
        engine = self._require_engine()
        try:
            return [
                ConversationRef(session_id=s.session_id, title=s.title, started_at=s.started_at,
                                last_at=s.last_at, turn_count=s.turn_count)
                for s in engine.list_conversations()
            ]
        except Exception as exc:
            raise map_engine_error(exc, context="Listing conversations")

    def load_conversation(self, session_id: uuid.UUID) -> List[ChatMessage]:
        """
        Rebuilds the conversation as it was shown. [Doc N] numbers are conversation-wide: turn k's new
        evidence is numbered first_doc_number, first_doc_number + 1, ... so one map from number to chunk
        covers every tag in every answer, including a follow-up citing an earlier turn's excerpt.

        A chat answer keeps its tags, so its cards are exactly what it cites. A Reasoned Answer is stored
        without tags (its own numbering would collide), so its cards are the evidence it showed first.
        """
        engine = self._require_engine()
        modules = _import_engine()
        try:
            turns = engine.get_conversation(session_id)
            number_to_chunk: Dict[int, uuid.UUID] = {}
            for turn in turns:
                for offset, chunk_id in enumerate(turn.evidence_chunk_ids):
                    number_to_chunk[turn.first_doc_number + offset] = chunk_id
            chunks = {c.chunk_id: c for c in engine.get_chunks(list(dict.fromkeys(number_to_chunk.values())))}

            messages: List[ChatMessage] = []
            for turn in turns:
                messages.append(ChatMessage(role=MessageRole.USER, text=turn.question, created_at=turn.created_at))
                text = turn.answer_text
                try:
                    text = modules["normalize_citation_tags"](text, 0, set(number_to_chunk))
                except Exception as exc:
                    logger.warning(f"Citation normalization failed for a stored turn: {exc}")
                cited = [int(n) for n in dict.fromkeys(_DOC_TAG.findall(text))]
                numbers = cited or [turn.first_doc_number + i for i in range(len(turn.evidence_chunk_ids))]
                evidence = tuple(
                    self._map_chunk(number, chunks[number_to_chunk[number]])
                    for number in numbers
                    if number in number_to_chunk and number_to_chunk[number] in chunks
                )
                messages.append(ChatMessage(
                    role=MessageRole.ASSISTANT,
                    text=text,
                    outcome=TurnOutcome.ANSWERED,
                    evidence=evidence,
                    created_at=turn.created_at,
                    missing_evidence=len([n for n in numbers if n in number_to_chunk]) - len(evidence),
                ))
            return messages
        except Exception as exc:
            raise map_engine_error(exc, context="Loading a conversation")

    def delete_conversation(self, session_id: uuid.UUID) -> None:
        engine = self._require_engine()
        try:
            engine.delete_conversation(session_id)
        except Exception as exc:
            raise map_engine_error(exc, context="Deleting a conversation")

    def list_searches(self) -> List[SearchRecordRef]:
        engine = self._require_engine()
        try:
            return [
                SearchRecordRef(record_id=r.id, query=r.query, mode=SearchMode(r.mode.value),
                                hit_count=r.hit_count, created_at=r.created_at)
                for r in engine.list_searches()
            ]
        except Exception as exc:
            raise map_engine_error(exc, context="Listing past searches")

    def load_search(self, record_id: uuid.UUID) -> SearchOutcome:
        """The hits as shown then, in their original rank, with their original scores."""
        engine = self._require_engine()
        try:
            record = engine.get_search(record_id)
            if record is None:
                raise InvalidRequestError(tr("That search is no longer in the history."))
            chunks = {c.chunk_id: c for c in engine.get_chunks(list(record.chunk_ids))}
            hits = []
            for rank, (chunk_id, score) in enumerate(zip(record.chunk_ids, record.scores), start=1):
                chunk = chunks.get(chunk_id)
                if chunk is not None:
                    hits.append(self._map_hit(rank, chunk.model_copy(update={"relevance_score": score})))
            return SearchOutcome(
                query=record.query,
                hits=tuple(hits),
                execution_time_ms=int(record.execution_time_ms),
                mode=SearchMode(record.mode.value),
                saved_at=record.created_at,
                missing_hits=len(record.chunk_ids) - len(hits),
            )
        except Exception as exc:
            raise map_engine_error(exc, context="Loading a past search")

    def delete_search(self, record_id: uuid.UUID) -> None:
        engine = self._require_engine()
        try:
            engine.delete_search(record_id)
        except Exception as exc:
            raise map_engine_error(exc, context="Deleting a past search")

    def list_reports(self) -> List[ReportRef]:
        engine = self._require_engine()
        try:
            return [
                ReportRef(report_id=r.id, topic=r.topic, status=ReportRunStatus(r.status.value),
                          created_at=r.created_at, completed_at=r.completed_at,
                          section_count=r.section_count, evidence_count=r.evidence_count, title=r.title)
                for r in engine.list_reports(limit=200)
            ]
        except Exception as exc:
            raise map_engine_error(exc, context="Listing research reports")

    def load_report(self, report_id: uuid.UUID) -> ReportDocument:
        engine = self._require_engine()
        try:
            report = engine.get_report(report_id)
            if report is None:
                raise InvalidRequestError(tr("That report no longer exists."))
            return self._map_report(report)
        except Exception as exc:
            raise map_engine_error(exc, context="Loading a research report")

    def load_report_plan(self, report_id: uuid.UUID) -> ReportPlanDraft:
        engine = self._require_engine()
        try:
            report = engine.get_report(report_id)
            if report is None:
                raise InvalidRequestError(tr("That research plan is no longer available; scope it again."))
            expected_job_count, estimated_minutes = engine.plan_cost(report.plan)
            corpus = report.corpus
            return self._plan_draft(
                report.id, report.plan,
                indexed_source_count=corpus.indexed_source_count if corpus else report.indexed_source_count,
                indexed_chunk_count=corpus.indexed_chunk_count if corpus else 0,
                expected_job_count=expected_job_count,
                estimated_minutes=estimated_minutes,
            )
        except Exception as exc:
            raise map_engine_error(exc, context="Reopening a research plan")

    @staticmethod
    def _plan_draft(report_id: uuid.UUID, plan: Any, **counts: int) -> ReportPlanDraft:
        from app.core.config import settings
        return ReportPlanDraft(
            max_questions=settings.REPORT_MAX_SUB_QUESTIONS,
            max_sections=settings.REPORT_MAX_SECTIONS,
            report_id=report_id,
            topic=plan.topic,
            title=plan.title,
            scope_note=plan.scope_note,
            sections=tuple(
                ReportOutlineDraft(
                    key=section.key,
                    title=section.title,
                    brief=section.brief,
                    questions=tuple(q.text for q in plan.sub_questions_for(section.key)),
                )
                for section in plan.sections
            ),
            **counts,
        )

    @staticmethod
    def _apply_edits(stored_plan: Any, draft: ReportPlanDraft) -> Any:
        """
        Rebuilds the engine's plan from the user's edited draft.

        Section keys are carried through, not regenerated: the engine re-attaches evidence by key across
        plan revisions, so a reordered or renamed section keeps its identity. A section the user deleted
        simply does not appear, and its sub-questions go with it.
        """
        modules = _import_engine()
        by_key = {section.key: section for section in stored_plan.sections}

        sections = []
        questions = []
        for order_index, edited in enumerate(draft.sections):
            original = by_key.get(edited.key)
            base = original if original is not None else None
            sections.append(
                (base.model_copy(update={"title": edited.title, "brief": edited.brief,
                                         "order_index": order_index})
                 if base is not None else
                 modules["OutlineSection"](key=edited.key or f"u{order_index + 1}",
                                           title=edited.title, brief=edited.brief,
                                           order_index=order_index))
            )
            for text in edited.questions:
                if text.strip():
                    questions.append(modules["SubQuestion"](
                        text=text.strip(), section_key=sections[-1].key,
                        order_index=len(questions),
                    ))

        return stored_plan.model_copy(update={"sections": sections, "sub_questions": questions,
                                              "title": draft.title.strip()})

    def _map_report(self, report: Any) -> ReportDocument:
        """
        Renders the engine's report with clickable citations and hydrates the evidence behind them.

        `link_citations=True` is what turns `[Doc 7]` into `[Doc 7](izvoria://doc/7)`; the file on disk keeps
        plain tags, so what the user saves is not littered with an internal URL scheme.
        """
        modules = _import_engine()
        markdown = modules["markdown_renderer"].render(report, link_citations=True)
        try:
            display_markdown, formulas = self._typeset(markdown)
        except Exception as exc:
            logger.warning(f"Formulas could not be typeset: {exc}")
            display_markdown, formulas = "", ()

        evidence: List[Evidence] = []
        try:
            cited = set(report.cited_doc_numbers)
            entries = [e for e in report.evidence if e.doc_number in cited]
            chunks = {c.chunk_id: c for c in self._engine.get_chunks([e.chunk_id for e in entries])}
            for entry in entries:
                chunk = chunks.get(entry.chunk_id)
                evidence.append(Evidence(
                    doc_number=entry.doc_number,
                    chunk_id=entry.chunk_id,
                    source_id=entry.source_id,
                    start_sec=entry.start_sec,
                    end_sec=entry.end_sec,
                    # A re-ingest can delete the chunk; the bank's stored digest still names the source.
                    excerpt=(chunk.raw_text if chunk is not None else entry.digest) or "",
                    speakers=tuple(entry.speaker_labels),
                    clip_path=getattr(chunk, "physical_path", None) if chunk is not None else None,
                    media_kind=self._media_kind(
                        getattr(chunk, "physical_path", None) if chunk is not None else None,
                        getattr(chunk, "extracted_file_id", None) if chunk is not None else None,
                        self._is_document(entry),
                        self._is_image(entry),
                    ),
                    location=self._location(entry),
                    **self._anchor(entry),
                ))
        except Exception as exc:
            # A report whose citations cannot be hydrated is still worth reading.
            logger.warning(f"Could not hydrate report evidence: {exc}")

        return ReportDocument(
            report_id=report.id,
            topic=report.topic,
            title=report.title,
            markdown=markdown,
            status=ReportRunStatus(report.status.value),
            mode=ReportMode(report.mode.value),
            evidence=tuple(evidence),
            markdown_path=report.markdown_path,
            section_count=len(report.written_sections),
            uncovered_count=len(report.uncovered_sections),
            rounds_used=report.rounds_used,
            indexed_source_count=report.indexed_source_count,
            swept_source_count=report.swept_source_count,
            display_markdown=display_markdown,
            formulas=formulas,
        )

    def hydrate_evidence(self, chunk_ids: List[uuid.UUID]) -> List[Evidence]:
        engine = self._require_engine()
        try:
            chunks = engine.get_chunks(list(chunk_ids))
            # get_chunks collapses duplicates and silently drops ids that no longer exist, so
            # the result is keyed by chunk_id rather than zipped positionally with the request.
            by_id = {chunk.chunk_id: chunk for chunk in chunks}
            evidence: List[Evidence] = []
            for number, chunk_id in enumerate(chunk_ids, start=1):
                chunk = by_id.get(chunk_id)
                if chunk is not None:
                    evidence.append(self._map_chunk(number, chunk))
            return evidence
        except Exception as exc:
            raise map_engine_error(exc, context="Loading cited excerpts")

    # ---------- ingestion ----------

    def ingest(self, path: str, mode: IngestMode, language: str) -> IngestionSummary:
        return self.ingest_batch(IngestBatchSpec(targets=(path,), mode=mode, language=language))

    def ingest_batch(self, spec: IngestBatchSpec) -> IngestionSummary:
        self._require_engine()
        # A batch is transcribed and indexed in its own language, so the engine is rebuilt in it first
        self.switch_language(spec.language)
        engine = self._require_engine()
        modules = _import_engine()
        try:
            glossary = None
            if spec.mode in (IngestMode.VIDEO, IngestMode.AUDIO) and spec.glossary_key:
                option = self._catalog().find(spec.language, spec.glossary_key)
                if option is None:
                    raise InvalidRequestError(tr("The chosen glossary is no longer available. Pick another one."))
                glossary = modules["GlossaryChoice"](industry=option.industry, root=option.root)
            kind = modules["SourceType"](spec.mode.value)
            targets = list(spec.targets)
            report = engine.ingest(kind, targets[0] if len(targets) == 1 else targets, glossary=glossary)
            return IngestionSummary(
                target_path=report.target_path,
                scanned=report.total_files_scanned,
                succeeded=report.successful_ingestions,
                failed=report.failed_ingestions,
                vectors_created=report.vectors_created,
                clips_extracted=report.clips_extracted,
                pages_converted=report.pages_converted,
                images_described=report.images_described,
                duration_seconds=report.total_duration_seconds,
                errors=tuple(sorted(report.errors.items())),
                files_of_kind=report.files_of_kind,
                skipped_by_kind=tuple(sorted(report.skipped_by_kind.items())),
                stopped=report.cancelled,
                removed=report.removed_unfinished,
            )
        except Exception as exc:
            raise map_engine_error(exc, context=f"{spec.mode.value.capitalize()} ingestion")

    def request_ingest_stop(self) -> bool:
        """GUI thread, bypassing the worker on purpose -- see IEngineGateway. Never raises."""
        if self._engine is None:
            return False
        try:
            return bool(self._engine.cancel_ingestion())
        except Exception as exc:
            logger.error(f"Could not ask the batch to stop: {exc}")
            return False

    def accepted_suffixes(self) -> Dict[IngestMode, FrozenSet[str]]:
        from app.features.document_conversion.service.conversion_api import DOCUMENT_KINDS
        from app.features.scanner.utils.filters import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
        return {
            IngestMode.VIDEO: frozenset(VIDEO_EXTENSIONS),
            IngestMode.AUDIO: frozenset(AUDIO_EXTENSIONS),
            IngestMode.DOCUMENT: frozenset(DOCUMENT_KINDS),
            IngestMode.IMAGE: frozenset(IMAGE_EXTENSIONS),
        }

    # ---------- glossaries (files only) ----------

    def _catalog(self) -> GlossaryCatalog:
        if self._glossaries is None:
            from app.core.config import settings
            data = Path(settings.DATA_DIR) / settings.ENV
            self._glossaries = GlossaryCatalog(
                builtin_root=settings.BASE_DIR / "data" / "glossaries",
                imported_root=data / "glossaries",
                state_file=data / "glossary_choice.json",
                configured_industry=settings.APPLIANCE_INDUSTRY,
            )
        return self._glossaries

    def glossary_options(self, language: str) -> List[GlossaryOption]:
        return self._catalog().options(language)

    def default_glossary(self, language: str) -> Optional[str]:
        return self._catalog().default(language)

    def remember_glossary(self, language: str, key: Optional[str]) -> None:
        self._catalog().remember(language, key)

    def import_glossary(self, language: str, path: str) -> GlossaryOption:
        try:
            return self._catalog().import_file(language, path)
        except GlossaryImportError as exc:
            details = "\n".join(f"• {problem}" for problem in exc.problems[:8])
            raise InvalidRequestError(f"{exc}\n{details}".strip())

    # ---------- library ----------

    def list_library(self) -> List[LibrarySource]:
        engine = self._require_engine()
        try:
            sources = engine.list_sources()
            profiled = {p.source_id: p.profile for p in engine.list_source_profiles()}
            return [self._library_source(source, profiled.get(source.id), source.id in profiled)
                    for source in sources]
        except Exception as exc:
            raise map_engine_error(exc, context="Listing the library")

    def edit_source_profile(self, source_id: uuid.UUID, title: str, topic: str) -> LibrarySource:
        engine = self._require_engine()
        try:
            profile = engine.edit_source_profile(source_id, title, topic)
            return LibrarySource(source_id=source_id, name="", source_type="", title=profile.title,
                                 topic=profile.topic or "", indexed=True)
        except Exception as exc:
            raise map_engine_error(exc, context="Saving a title and topic")

    def delete_source(self, source_id: uuid.UUID) -> int:
        engine = self._require_engine()
        try:
            return engine.delete_source(source_id).files_removed
        except Exception as exc:
            raise map_engine_error(exc, context="Deleting a file from the library")

    @staticmethod
    def _library_source(source: Any, profile: Any, indexed: bool) -> LibrarySource:
        return LibrarySource(
            source_id=source.id,
            name=source.name,
            source_type=getattr(source.source_type, "value", str(source.source_type)),
            language=getattr(source, "language", None),
            created_at=getattr(source, "created_at", None),
            title=profile.title if profile is not None else "",
            topic=(profile.topic or "") if profile is not None else "",
            indexed=indexed,
        )

    # ---------- reports: rename and PDF ----------

    def rename_report(self, report_id: uuid.UUID, title: str) -> ReportRef:
        engine = self._require_engine()
        try:
            renamed = engine.rename_research_report(report_id, " ".join(title.split()))
            if renamed is None:
                raise InvalidRequestError(tr("That report no longer exists."))
            return ReportRef(report_id=renamed.id, topic=renamed.topic, status=ReportRunStatus(renamed.status.value),
                             created_at=getattr(renamed, "created_at", None),
                             completed_at=getattr(renamed, "completed_at", None),
                             section_count=len(getattr(renamed, "written_sections", []) or []),
                             evidence_count=len(getattr(renamed, "evidence", []) or []), title=renamed.title)
        except Exception as exc:
            raise map_engine_error(exc, context="Renaming a report")

    def export_report_pdf(self, report_id: uuid.UUID) -> bytes:
        engine = self._require_engine()
        modules = _import_engine()
        try:
            report = engine.get_report(report_id)
            if report is None:
                raise InvalidRequestError(tr("That report no longer exists."))
            return modules["ReportExportAPI"]().pdf(report)
        except Exception as exc:
            raise map_engine_error(exc, context="Exporting a report as PDF")

    # ---------- formulas ----------

    @staticmethod
    def _typeset(markdown: str) -> Tuple[str, Tuple[MathFormula, ...]]:
        """
        `markdown` with every formula (the one rule the PDF and the web page use: math_text.find_math) replaced by
        an `izvoria-math://N` image, and the formulas typeset to SVG in black -- the report widget tints them to
        the theme's text colour, so light and dark need no second rendering. A formula that cannot be typeset
        stays visible as code. Citation links are untouched.
        """
        modules = _import_engine()
        found = modules["math_text"].find_math(markdown)
        if not found:
            return "", ()
        formulas: List[MathFormula] = []
        parts: List[str] = []
        position = 0
        for start, end, span in found:
            parts.append(markdown[position:start])
            latex = " ".join(span.latex.split())
            try:
                rendered = modules["math_render"].render(latex, 13.0, span.display, color="#000000")
            except Exception as exc:
                logger.debug(f"Formula left as text: {exc}")
                parts.append(f"`{latex}`")
                position = end
                continue
            index = len(formulas)
            formulas.append(MathFormula(index=index, latex=latex, svg=rendered.svg, display=span.display))
            line_start = markdown.rfind("\n", 0, start) + 1
            line_end = markdown.find("\n", end)
            line_end = len(markdown) if line_end == -1 else line_end
            alone = not markdown[line_start:start].strip() and not markdown[end:line_end].strip()
            image = f"![formula](izvoria-math://{index})"
            parts.append(f"\n\n{image}\n\n" if span.display and alone else image)
            position = end
        parts.append(markdown[position:])
        return "".join(parts), tuple(formulas)

    # ---------- mapping ----------

    def _map_qa_response(self, response: Any) -> ChatMessage:
        evidence = self._map_citations(response.citations)
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            text=self._normalized_answer(response),
            outcome=TurnOutcome.ANSWERED,
            evidence=evidence,
            latency_ms=response.inference_time_ms,
            created_at=datetime.now(timezone.utc),
            scoped_source=getattr(response, "scoped_source_title", None),
        )

    def _map_reasoned(self, result: Any) -> ChatMessage:
        reasoning = tuple(
            ReasoningStep(
                iteration=step.iteration,
                decision=step.decision,
                interim_analysis=step.interim_analysis,
                refined_query=step.refined_query,
                chunks_added=step.chunks_added,
            )
            for step in result.iteration_trace
        )

        if result.qa_response is None:
            # The reasoner wants a narrower question. This is the common branch, not an edge case.
            return ChatMessage(
                role=MessageRole.ASSISTANT,
                text=result.clarification_question or "Could you narrow that question?",
                outcome=TurnOutcome.NEEDS_CLARIFICATION,
                reasoning=reasoning,
                total_iterations=result.total_iterations,
                created_at=datetime.now(timezone.utc),
            )

        return ChatMessage(
            role=MessageRole.ASSISTANT,
            text=self._normalized_answer(result.qa_response),
            outcome=TurnOutcome.ANSWERED,
            evidence=self._map_citations(result.qa_response.citations),
            reasoning=reasoning,
            critique_unresolved=result.critique_unresolved,
            total_iterations=result.total_iterations,
            latency_ms=result.qa_response.inference_time_ms,
            created_at=datetime.now(timezone.utc),
            scoped_source=getattr(result.qa_response, "scoped_source_title", None),
        )

    def _normalized_answer(self, response: Any) -> str:
        """
        `QAResponse.generated_answer` is the raw model text, while `citations` was parsed from a
        normalized copy. So the text can still hold a grouped tag ("[Doc 1, 3]") that the citation
        list has already split into separate entries. Re-normalizing with the citation list's own
        numbers makes text and citations agree, which is what lets the bubble turn each `[Doc N]`
        into a link with a plain regex.
        """
        modules = _import_engine()
        valid_numbers = {
            number for number in (self._doc_number(c.doc_id) for c in response.citations)
            if number is not None
        }
        try:
            return modules["normalize_citation_tags"](
                response.generated_answer, 0, valid_numbers
            )
        except Exception as exc:
            logger.warning(f"Citation normalization failed, showing raw answer text: {exc}")
            return response.generated_answer

    def _map_citations(self, citations: Sequence[Any]) -> Tuple[Evidence, ...]:
        """
        Citations carry ids, timestamps and a resolved path but no text, so the excerpts are
        fetched in one extra indexed read (no model, no VRAM). If that read fails the cards still
        render with their timespan and clip -- an answer must never be shown without its evidence
        just because the excerpt lookup had a bad day.
        """
        excerpts: Dict[uuid.UUID, Any] = {}
        chunk_ids = [c.chunk_id for c in citations]
        if chunk_ids and self._engine is not None:
            try:
                excerpts = {
                    chunk.chunk_id: chunk for chunk in self._engine.get_chunks(chunk_ids)
                }
            except Exception as exc:
                logger.warning(f"Could not hydrate citation excerpts: {exc}")

        evidence: List[Evidence] = []
        for citation in citations:
            chunk = excerpts.get(citation.chunk_id)
            number = self._doc_number(citation.doc_id)
            evidence.append(Evidence(
                doc_number=number if number is not None else len(evidence) + 1,
                chunk_id=citation.chunk_id,
                source_id=citation.source_id,
                start_sec=citation.start_sec,
                end_sec=citation.end_sec,
                excerpt=getattr(chunk, "raw_text", "") or "",
                speakers=tuple(getattr(chunk, "speaker_labels", ()) or ()),
                clip_path=citation.physical_path,
                media_kind=self._media_kind(citation.physical_path, citation.extracted_file_id,
                                            self._is_document(citation), self._is_image(citation)),
                location=self._location(citation),
                **self._anchor(citation),
            ))
        return tuple(evidence)

    def _map_hit(self, rank: int, chunk: Any) -> SearchHit:
        path = getattr(chunk, "physical_path", None)
        return SearchHit(
            rank=rank,
            chunk_id=chunk.chunk_id,
            source_id=chunk.source_id,
            # raw_text is the verbatim transcript; text_payload carries generated context that is
            # not citable evidence. Fall back only when a chunk has no separate raw text.
            text=chunk.raw_text or chunk.text_payload,
            start_sec=chunk.start_sec,
            end_sec=chunk.end_sec,
            relevance_score=chunk.relevance_score,
            rerank_score=chunk.rerank_score,
            speakers=tuple(chunk.speaker_labels or ()),
            clip_path=path,
            media_kind=self._media_kind(path, chunk.extracted_file_id, self._is_document(chunk),
                                        self._is_image(chunk)),
            location=self._location(chunk),
            **self._anchor(chunk),
        )

    def _map_chunk(self, number: int, chunk: Any) -> Evidence:
        path = getattr(chunk, "physical_path", None)
        return Evidence(
            doc_number=number,
            chunk_id=chunk.chunk_id,
            source_id=chunk.source_id,
            start_sec=chunk.start_sec,
            end_sec=chunk.end_sec,
            excerpt=chunk.raw_text or chunk.text_payload,
            speakers=tuple(chunk.speaker_labels or ()),
            clip_path=path,
            media_kind=self._media_kind(path, chunk.extracted_file_id, self._is_document(chunk),
                                        self._is_image(chunk)),
            location=self._location(chunk),
            **self._anchor(chunk),
            # A hydration read is unranked: relevance is hard-coded 0.0 and rerank is None
            # upstream, so leaving both unset keeps meaningless numbers off the card.
        )

    @staticmethod
    def _media_kind(path: Optional[str], extracted_file_id: Optional[uuid.UUID],
                    is_document: bool = False, is_image: bool = False) -> MediaKind:
        """
        A chunk with an extracted clip gets a file that *is* the excerpt. Without one, the engine
        falls back to the entire original source (the audio-only pipeline cuts no clips), which
        the player has to seek into. A document opens whole; its citation names the page. An
        image opens whole too, and its card previews it.
        """
        if not path:
            return MediaKind.UNRESOLVED
        if is_image:
            return MediaKind.IMAGE
        if is_document:
            return MediaKind.DOCUMENT
        return MediaKind.CLIP if extracted_file_id else MediaKind.FULL_SOURCE

    @staticmethod
    def _anchor_value(item: Any) -> Optional[str]:
        kind = getattr(item, "anchor_kind", None)
        return getattr(kind, "value", kind)

    @classmethod
    def _is_document(cls, item: Any) -> bool:
        """
        A chunk, citation or report entry anchored by anything but time: page, lines, section or
        image. A missing anchor is a recording, as it was before documents existed.
        """
        return cls._anchor_value(item) not in (None, "time")

    @classmethod
    def _is_image(cls, item: Any) -> bool:
        return cls._anchor_value(item) == "image"

    @classmethod
    def _anchor(cls, item: Any) -> dict:
        """The raw anchor behind a location, so a source can be opened at its page or lines, not just named."""
        return {
            "anchor_kind": cls._anchor_value(item) or "time",
            "page_start": getattr(item, "page_start", None),
            "page_end": getattr(item, "page_end", None),
        }

    def _location(self, item: Any) -> str:
        """A document excerpt's "p. 7 · Article 7" label; empty for a recording, shown by its time range."""
        if not self._is_document(item):
            return ""
        kind = getattr(item.anchor_kind, "value", item.anchor_kind)
        return _import_engine()["format_location"](
            kind, page_start=item.page_start, page_end=item.page_end, section_path=item.section_path)

    @staticmethod
    def _doc_number(doc_id: str) -> Optional[int]:
        digits = "".join(ch for ch in str(doc_id) if ch.isdigit())
        return int(digits) if digits else None

    def _on_job_progress(self, phase: str, state: str, source_id, detail=None) -> None:
        """
        Called by JobManager on the worker thread, once per file per phase. It must stay trivial:
        the listener above it only emits a Qt signal.
        """
        if self._progress is None:
            return
        try:
            self._progress(ProgressTick(
                phase=str(phase),
                state=JobProgressState(state),
                source_id=source_id,
                detail=detail,
            ))
        except Exception as exc:
            logger.debug(f"Progress listener rejected a tick: {exc}")

    def _require_engine(self):
        if self._engine is None:
            raise ApplianceOfflineError(tr("The appliance is not running. Start it first."))
        return self._engine
