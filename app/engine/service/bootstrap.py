# Canvas: engine_bootstrap_v2
# Path: app/engine/service/bootstrap.py

import logging
import os
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from app.core.config import settings
from app.core.language.service.language_api import get_language_pack
from app.core.database.domain.interfaces import IDatabaseManager
from app.core.database.service.manager import db_manager
from app.core.jobs.data.repositories import JobRepository
from app.core.jobs.service.manager import JobManager
from app.core.model_manager.data.headroom_vram_monitor import HeadroomVramMonitor
from app.core.model_manager.data.vram_monitor import PyTorchVramMonitor
from app.core.model_manager.domain.interfaces import IVramMonitor
from app.core.model_manager.service.orchestrator import ModelManagerOrchestrator
from app.core.model_manager.utils.background_worker import BackgroundModelWorker
from app.core.model_manager.service.async_model_service import AsyncModelService
from app.core.model_manager.domain.entities import ModelManifest
from app.core.model_manager.domain.enums import ModelType

from app.features.storage.data.file_manager import FileManager
from app.features.source_removal.data.source_removal_repository import PostgresSourceRemovalRepository
from app.features.source_removal.service.source_removal_api import SourceRemovalAPI
from app.features.storage.data.repositories import StorageRepository
from app.features.storage.service.storage_api import StorageAPI
from app.features.scanner.service.scanner import FileScanner

from app.features.audio_extractor.data.ffmpeg_adapter import FFmpegAdapter as AudioFFmpegAdapter
from app.features.audio_extractor.data.repositories import AudioExtractionRepository
from app.features.audio_extractor.service.extractor_api import AudioExtractorAPI

from app.features.vad.data.nemo_adapter import NeMoVadAdapter
from app.features.vad.data.repositories import VadRepository
from app.features.vad.service.vad_api import VadAPI

from app.features.domain_adaptation.data.repositories import DomainAdaptationRepository
from app.features.domain_adaptation.data.scout_adapter import ScoutWhisperAdapter
from app.features.domain_adaptation.data.llama_adapter import LlamaAdapter
from app.features.domain_adaptation.utils.smart_sampler import SmartSampler
from app.features.domain_adaptation.service.adaptation_api import DomainAdaptationAPI

from app.features.transcription.data.repositories import TranscriptRepository
from app.features.transcription.service.transcription_api import TranscriptionAPI
from app.features.transcription.data.faster_whisper_adapter import FasterWhisperAdapter

from app.features.hallucination_correction.service.correction_api import CorrectionAPI

from app.features.diarization.data.repositories import DiarizationRepository
from app.features.diarization.service.diarization_api import DiarizationAPI
from app.features.diarization.data.nemo_adapter import NeMoDiarizationAdapter

from app.features.sentence_reconstruction.data.repositories import PostgresSentenceRepository
from app.features.sentence_reconstruction.service.reconstruction_api import SentenceReconstructionAPI
from app.features.sentence_reconstruction.data.punctuation_adapter import PunctuationAdapter
from app.features.sentence_reconstruction.data.whisper_punctuation_adapter import WhisperPunctuationAdapter

from app.features.domain_phonetic_correction.data.repositories import DomainPhoneticRepository
from app.features.domain_phonetic_correction.data.qwen_adapter import QwenDomainAdapter
from app.features.domain_phonetic_correction.service.correction_api import DomainPhoneticCorrectionAPI

from app.features.source_profile.data.llm_profile_adapter import LlmProfileAdapter
from app.features.source_profile.data.postgres_profile_repo import PostgresSourceProfileRepository
from app.features.source_profile.service.source_profile_api import SourceProfileAPI
from app.orchestration.service.phases.source_scope_phase import SourceScopePhase
from app.features.contextual_retrieval.data.repositories import ContextualRepository
from app.features.contextual_retrieval.data.slm_adapter import SLMContextAdapter
from app.features.contextual_retrieval.service.contextualizer_api import ContextualizerAPI

from app.features.document_conversion.data.markitdown_converter import MarkItDownConverter
from app.features.document_conversion.data.pdfium_reader import PdfiumReader
from app.features.document_conversion.data.pdfplumber_layout import PdfplumberLayoutExtractor
from app.features.document_conversion.data.plain_text_decoder import CharsetTextDecoder
from app.features.document_conversion.data.rapidocr_engine import RapidOcrEngine
from app.features.document_conversion.data.repositories import ConvertedDocumentRepository
from app.features.document_conversion.data.rtf_reader import StripRtfReader
from app.features.document_conversion.service.conversion_api import DocumentConversionAPI
from app.features.document_structuring.service.structuring_api import DocumentStructuringAPI

from app.features.visual_cue_detection.data.qwen_detector_adapter import QwenDetectorAdapter
from app.features.visual_cue_detection.service.detection_api import VisualCueDetectionAPI

from app.features.frame_extraction.data.ffmpeg_adapter import FFmpegExtractionAdapter as FrameFFmpegAdapter
from app.features.frame_extraction.data.repositories import FrameExtractionRepository
from app.features.frame_extraction.service.extraction_api import FrameExtractionAPI
from app.features.frame_extraction.utils.quality_filter import QualityFilter
from app.features.frame_extraction.utils.frame_deduplicator import FrameDeduplicator

from app.features.visual_analysis.data.vlm_adapter import QwenVLMAdapter
from app.features.image_description.data.repositories import ImageDescriptionRepository
from app.features.image_description.service.image_description_api import ImageDescriptionAPI
from app.features.visual_analysis.data.repositories import VisualAnalysisRepository
from app.features.visual_analysis.service.analysis_api import VisualAnalysisAPI

from app.features.visual_hallucination_correction.data.slm_adapter import QwenHallucinationAdapter
from app.features.visual_hallucination_correction.data.repositories import VisualHallucinationRepository
from app.features.visual_hallucination_correction.service.correction_api import VisualHallucinationCorrectionAPI

from app.features.visual_context_synthesis.data.slm_adapter import VisualSLMAdapter
from app.features.visual_context_synthesis.data.repositories import VisualSynthesisRepository
from app.features.visual_context_synthesis.service.synthesis_api import VisualSynthesisAPI

from app.features.context_unification.data.repositories import ContextUnificationRepository
from app.features.context_unification.service.unification_api import UnificationAPI

from app.features.clip_extractor.data.ffmpeg_video_adapter import FFmpegVideoAdapter as ClipFFmpegAdapter
from app.features.clip_extractor.data.repositories import VideoClipRepository
from app.features.clip_extractor.service.extractor_api import ClipExtractorAPI

from app.features.media_compaction.data.ffmpeg_transcoder import FFmpegTranscoder
from app.features.media_compaction.service.compaction_api import CompactionAPI

from app.features.rag_storage.data.postgres_rag_repo import PostgresRagRepository
from app.features.rag_storage.data.hf_embedder import HuggingFaceEmbeddingAdapter
from app.features.rag_storage.service.storage_api import RAGStorageService

from app.features.rag_retrieval.data.embedding_adapter import HuggingFacePromptAdapter
from app.features.rag_retrieval.data.postgres_search_repo import PostgresSearchRepository
from app.features.rag_retrieval.service.retrieval_api import RetrievalAPI

from app.features.rag_reranking.data.cross_encoder_adapter import CrossEncoderRerankerAdapter
from app.features.rag_reranking.service.rerank_api import RerankAPI

from app.features.retrieval_hallucination_scrubber.data.slm_adapter import QwenRetrievalScrubberAdapter
from app.features.retrieval_hallucination_scrubber.service.scrubber_api import RetrievalScrubberAPI

from app.features.qa_generation.data.llama_cpp_generation_adapter import LlamaCppGenerationAdapter
from app.features.qa_generation.service.generation_api import QAGenerationAPI

from app.features.qa_reasoning.data.qwen_reasoner_adapter import QwenReasonerAdapter
from app.features.qa_reasoning.service.reasoning_api import ReasoningAPI

from app.features.session_memory.data.repositories import SessionMemoryRepository
from app.features.session_memory.service.session_memory_api import SessionMemoryAPI
from app.features.search_history.data.repositories import SearchHistoryRepository
from app.features.search_history.service.search_history_api import SearchHistoryAPI
from app.features.deep_research_report.data.report_llm_adapter import LlamaCppReportAdapter
from app.features.deep_research_report.data.postgres_report_repo import PostgresReportRepository
from app.features.deep_research_report.data.report_file_store import NoReportFileStore, ReportFileStore
from app.features.deep_research_report.service.report_api import ReportAuthoringAPI

from app.orchestration.service.phases.scan_phase import ScanPhase
from app.orchestration.service.phases.ingest_phase import IngestPhase
from app.orchestration.service.phases.extract_audio_phase import ExtractAudioPhase
from app.orchestration.service.phases.vad_phase import VadPhase
from app.orchestration.service.phases.domain_adaptation_phase import DomainAdaptationPhase
from app.orchestration.service.phases.transcribe_phase import TranscribePhase
from app.orchestration.service.phases.hallucination_correction_phase import HallucinationCorrectionPhase
from app.orchestration.service.phases.diarize_phase import DiarizePhase
from app.orchestration.service.phases.sentence_reconstruction_phase import SentenceReconstructionPhase
from app.orchestration.service.phases.domain_phonetic_correction_phase import DomainPhoneticCorrectionPhase
from app.orchestration.service.phases.contextual_retrieval_phase import ContextualRetrievalPhase
from app.orchestration.service.phases.document_conversion_phase import DocumentConversionPhase
from app.orchestration.service.phases.document_contextualization_phase import DocumentContextualizationPhase
from app.orchestration.service.phases.visual_cue_detection_phase import VisualCueDetectionPhase
from app.orchestration.service.phases.frame_extraction_phase import FrameExtractionPhase
from app.orchestration.service.phases.visual_analysis_phase import VisualAnalysisPhase
from app.orchestration.service.phases.visual_hallucination_correction_phase import VisualHallucinationCorrectionPhase
from app.orchestration.service.phases.visual_context_synthesis_phase import VisualContextSynthesisPhase
from app.orchestration.service.phases.context_unification_phase import ContextUnificationPhase
from app.orchestration.service.phases.clip_extraction_phase import ClipExtractionPhase
from app.orchestration.service.phases.storage_compaction_phase import StorageCompactionPhase
from app.orchestration.service.phases.rag_indexing_phase import RagIndexingPhase
from app.orchestration.service.phases.rag_retrieval_phase import RagRetrievalPhase
from app.orchestration.service.phases.rag_reranking_phase import RagRerankingPhase
from app.orchestration.service.phases.retrieval_scrubber_phase import RetrievalScrubberPhase
from app.orchestration.service.phases.qa_generation_phase import QAGenerationPhase
from app.orchestration.service.phases.reasoner_phase import ReasonerPhase
from app.orchestration.service.phases.research_scoping_phase import ResearchScopingPhase
from app.orchestration.service.phases.report_authoring_phase import ReportAuthoringPhase

from app.orchestration.service.pipelines.batch_media_pipeline import BatchMediaPipeline
from app.orchestration.service.pipelines.batch_audio_pipeline import BatchAudioPipeline
from app.orchestration.service.pipelines.batch_document_pipeline import BatchDocumentPipeline
from app.orchestration.service.pipelines.batch_image_pipeline import BatchImagePipeline
from app.orchestration.service.phases.image_description_phase import ImageDescriptionPhase
from app.orchestration.service.pipelines.live_retrieval_pipeline import LiveRetrievalPipeline
from app.orchestration.service.pipelines.live_verified_retrieval_pipeline import LiveVerifiedRetrievalPipeline
from app.orchestration.service.pipelines.live_qa_pipeline import LiveQAPipeline
from app.orchestration.service.pipelines.live_reasoning_pipeline import LiveReasoningPipeline
from app.orchestration.service.pipelines.deep_research_report_pipeline import DeepResearchReportPipeline

from app.engine.domain.interfaces import IIzvoriaEngine
from app.engine.service.izvoria_engine import IzvoriaEngine

logger = logging.getLogger(__name__)


@dataclass
class ModelKit:
    """
    Everything that holds or reaches a GPU model: one orchestrator per process and the live path's adapters.

    The appliance builds one per engine. The hosted API builds ONE and hands it to every firm's engine, so all
    firms share the same resident models (and the same llama-server) while each keeps its own database.
    """
    orchestrator: ModelManagerOrchestrator
    worker: BackgroundModelWorker
    async_service: AsyncModelService
    prompt_adapter: HuggingFacePromptAdapter
    reranker_adapter: CrossEncoderRerankerAdapter
    scrubber_adapter: QwenRetrievalScrubberAdapter
    qa_adapter: LlamaCppGenerationAdapter
    reasoner_adapter: QwenReasonerAdapter
    report_adapter: LlamaCppReportAdapter
    hf_embedder: HuggingFaceEmbeddingAdapter

    def warm_up(self) -> List[ModelType]:
        """
        Loads every pinned model and connects every external one now, so no request ever waits on a load and a
        missing weights file or a llama-server that is down fails at startup rather than on someone's question.
        Returns the types made resident.
        """
        pinned = {ModelType(t) for t in settings.MODEL_PINNED_TYPES}
        external = {ModelType(t) for t in settings.MODEL_EXTERNAL_TYPES}
        roles = [
            (ModelType.RAG_EMBEDDING, settings.RAG_EMBEDDING_MODEL_PATH,
             settings.RAG_EMBEDDING_VRAM_REQUIREMENT_MB, self.prompt_adapter),
            (ModelType.RAG_RERANKING, settings.RAG_RERANKER_MODEL_PATH,
             settings.RAG_RERANKER_VRAM_REQUIREMENT_MB, self.reranker_adapter),
            (ModelType.QA_GENERATION, settings.QA_GENERATION_MODEL_PATH,
             settings.QA_GENERATION_VRAM_REQUIREMENT_MB, self.qa_adapter),
            (ModelType.QA_REASONER, settings.QA_REASONER_MODEL_PATH,
             settings.QA_REASONER_VRAM_REQUIREMENT_MB, self.reasoner_adapter),
            (ModelType.REPORT_AUTHORING, settings.REPORT_AUTHORING_MODEL_PATH,
             settings.REPORT_AUTHORING_VRAM_REQUIREMENT_MB, self.report_adapter),
            (ModelType.RETRIEVAL_SCRUBBER, settings.RETRIEVAL_SCRUBBER_MODEL_PATH,
             settings.RETRIEVAL_SCRUBBER_VRAM_REQUIREMENT_MB, self.scrubber_adapter),
        ]
        warmed = []
        for model_type, path, vram_mb, loader in roles:
            if model_type not in pinned and model_type not in external:
                continue
            if model_type is ModelType.RAG_RERANKING and not os.path.exists(path):
                # The reranker is optional everywhere: without weights, search keeps RRF order
                logger.warning(f"No reranker weights at {path}; search keeps RRF order.")
                continue
            manifest = ModelManifest(model_type=model_type, model_path=path, required_vram_mb=vram_mb)
            self.orchestrator.warm_up(manifest, loader)
            warmed.append(model_type)
        return warmed

    def shutdown(self) -> None:
        """Frees every model, pinned ones included. Only when the process that owns the kit exits."""
        self.async_service.shutdown()
        self.orchestrator.shutdown_all({})


class IzvoriaBootstrapper:
    """
    Dependency Injection Container for the Izvoria Appliance.
    Initializes all core services, repositories, APIs, phases, and pipelines,
    and injects them into the final IzvoriaEngine facade.
    """

    @classmethod
    def switch_language(cls, engine: Optional[IIzvoriaEngine], code: str,
                        progress_listener: Optional[Callable] = None) -> IIzvoriaEngine:
        """
        Makes `code` the active language and returns a started engine built for it. Model paths are baked into
        the manifests at build time (a language's pack may swap the small models), so the engine is rebuilt
        rather than patched; that costs seconds, not a model load. Refused with EngineBusyError while a job
        holds the engine. The language is remembered, so the next start is in it too.
        """
        if engine is not None:
            engine.require_idle()
            engine.stop()
        previous = settings.APPLIANCE_LANGUAGE
        settings.use_language(code)
        try:
            rebuilt = cls.build(progress_listener=progress_listener)
            rebuilt.start()
        except Exception:
            # Leave the process in the language whose engine the caller can restart, not half-switched
            settings.use_language(previous)
            raise
        settings.remember_language(code)
        logger.info(f"Active language is now '{code}'.")
        return rebuilt

    @classmethod
    def build_model_kit(cls) -> ModelKit:
        """
        The process's one orchestrator and the live models' adapters. Pinned, external and strict residency come
        from settings: all empty/off on the appliance, so this is the keep-warm pool exactly as before.
        """
        vram_monitor: IVramMonitor = PyTorchVramMonitor()
        if settings.VRAM_HEADROOM_MB > 0:
            vram_monitor = HeadroomVramMonitor(vram_monitor, settings.VRAM_HEADROOM_MB)
        keep_warm = [ModelType(t) for t in settings.MODEL_KEEP_WARM_TYPES] if settings.MODEL_KEEP_WARM else []
        orchestrator = ModelManagerOrchestrator(
            vram_monitor,
            keep_warm_types=keep_warm,
            pinned_types=[ModelType(t) for t in settings.MODEL_PINNED_TYPES],
            external_types=[ModelType(t) for t in settings.MODEL_EXTERNAL_TYPES],
            strict_resident=settings.ENGINE_CONCURRENT_LIVE,
        )
        worker = BackgroundModelWorker(orchestrator)
        return ModelKit(
            orchestrator=orchestrator,
            worker=worker,
            async_service=AsyncModelService(worker),
            prompt_adapter=HuggingFacePromptAdapter(),
            reranker_adapter=CrossEncoderRerankerAdapter(),
            scrubber_adapter=QwenRetrievalScrubberAdapter(),
            qa_adapter=LlamaCppGenerationAdapter(),
            reasoner_adapter=QwenReasonerAdapter(),
            report_adapter=LlamaCppReportAdapter(),
            hf_embedder=HuggingFaceEmbeddingAdapter(),
        )

    @classmethod
    def build(cls, progress_listener: Optional[Callable] = None, *,
              database: Optional[IDatabaseManager] = None,
              vault_dir: Optional[Path] = None,
              reports_dir: Optional[Path] = None,
              kit: Optional[ModelKit] = None) -> IIzvoriaEngine:
        """
        `progress_listener(phase, state, source_id, detail)` is handed to the JobManager, which
        every Phase routes its per-file work through. A long-running caller (the desktop app)
        uses it to show batch ingestion progress, since the pipelines report nothing until they
        return. None keeps the CLI's behaviour exactly as it was.

        Without the keyword arguments this is the appliance's engine, exactly as before. The hosted API builds
        one engine per firm: the firm's `database`, `vault_dir` and `reports_dir`, and the process's shared `kit`,
        whose models outlive any one firm's engine.
        """
        logger.info("Initializing dependency injection container...")
        db = database or db_manager
        owns_model_service = kit is None
        kit = kit or cls.build_model_kit()

        # --- Core Infrastructure ---
        job_repo = JobRepository(db)
        job_manager = JobManager(job_repo, progress_listener=progress_listener)

        orchestrator = kit.orchestrator
        async_service = kit.async_service

        # --- Features: Storage & I/O ---
        storage_repo = StorageRepository(db)
        storage_api = StorageAPI(storage_repo, file_manager=FileManager(vault_dir) if vault_dir else None)
        scanner = FileScanner()

        # --- Features: Pre-Processing ---
        audio_repo = AudioExtractionRepository(db)
        ffmpeg_audio_adapter = AudioFFmpegAdapter(timeout_seconds=300)
        audio_extractor = AudioExtractorAPI(ffmpeg_adapter=ffmpeg_audio_adapter, repository=audio_repo,
                                            storage_api=storage_api)

        # --- Features: Audio Intelligence ---
        vad_repo = VadRepository(db)
        real_vad_adapter = NeMoVadAdapter()
        vad_api = VadAPI(vad_repo, orchestrator, real_vad_adapter)
        vad_manifest = ModelManifest(model_type=ModelType.VAD, model_path=settings.VAD_MODEL_PATH,
                                     required_vram_mb=settings.VAD_VRAM_REQUIREMENT_MB)

        domain_repo = DomainAdaptationRepository(db)
        domain_adaptation_api = DomainAdaptationAPI(
            repository=domain_repo, orchestrator=orchestrator,
            scout_adapter=ScoutWhisperAdapter(), llama_adapter=LlamaAdapter(), smart_sampler=SmartSampler()
        )

        transcript_repo = TranscriptRepository(db)
        real_transcribe_adapter = FasterWhisperAdapter()
        transcription_api = TranscriptionAPI(transcript_repo, vad_repo, orchestrator, real_transcribe_adapter)
        transcribe_manifest = ModelManifest(model_type=ModelType.TRANSCRIPTION, model_path=settings.WHISPER_MODEL_PATH,
                                            required_vram_mb=settings.WHISPER_VRAM_REQUIREMENT_MB)

        correction_api = CorrectionAPI(transcript_repository=transcript_repo, vad_repository=vad_repo)

        diarize_repo = DiarizationRepository(db)
        real_diarize_adapter = NeMoDiarizationAdapter()
        diarization_api = DiarizationAPI(diarize_repo, vad_repo, transcription_api, storage_api, orchestrator,
                                         real_diarize_adapter)
        diarize_manifest = ModelManifest(model_type=ModelType.DIARIZATION, model_path=settings.DIARIZATION_MODEL_PATH,
                                         required_vram_mb=settings.DIARIZATION_VRAM_REQUIREMENT_MB)

        sentence_repo = PostgresSentenceRepository(db)
        # The fullstop classifier only knows en/de/fr/it; other languages keep the punctuation Whisper wrote
        real_punctuation_adapter = (
            PunctuationAdapter() if get_language_pack().punctuation.source == "model" else WhisperPunctuationAdapter()
        )
        reconstruction_api = SentenceReconstructionAPI(sentence_repo, orchestrator, real_punctuation_adapter)
        punctuation_path = getattr(settings, "PUNCTUATION_MODEL_PATH", "models/fullstop-punctuation-multilingual-base")
        punctuation_manifest = ModelManifest(model_type=ModelType.SENTENCE_RECONSTRUCTION, model_path=punctuation_path,
                                             required_vram_mb=getattr(settings, "PUNCTUATION_VRAM_REQUIREMENT_MB",
                                                                      500.0))

        phonetic_repo = DomainPhoneticRepository(db)
        real_phonetic_adapter = QwenDomainAdapter()
        phonetic_correction_api = DomainPhoneticCorrectionAPI(repository=phonetic_repo, orchestrator=orchestrator,
                                                              patch_adapter=real_phonetic_adapter)
        phonetic_manifest = ModelManifest(model_type=ModelType.DOMAIN_PHONETIC_CORRECTION,
                                          model_path=settings.DOMAIN_PHONETIC_CORRECTION_MODEL_PATH,
                                          required_vram_mb=settings.DOMAIN_PHONETIC_CORRECTION_VRAM_REQUIREMENT_MB)

        # --- Feature: Source Profiles (each source's title and topic) ---
        # Written by the contextual SLM while it is loaded anyway; a chat question naming a source is resolved by the
        # answer model, borrowed like the follow-up rewrite (same manifest as QAGenerationAPI's, so it is the warm one)
        source_profile_api = SourceProfileAPI(
            repository=PostgresSourceProfileRepository(db),
            language_adapter=LlmProfileAdapter(),
            orchestrator=orchestrator,
            judge_manifest=ModelManifest(model_type=ModelType.QA_GENERATION,
                                         model_path=settings.QA_GENERATION_MODEL_PATH,
                                         required_vram_mb=settings.QA_GENERATION_VRAM_REQUIREMENT_MB),
            judge_loader=kit.qa_adapter
        )

        contextual_repo = ContextualRepository(db)
        real_slm_adapter = SLMContextAdapter()
        contextualizer_api = ContextualizerAPI(repository=contextual_repo, orchestrator=orchestrator,
                                               slm_adapter=real_slm_adapter, profile_api=source_profile_api)

        # --- Features: Documents (PDF / DOCX) and books & texts (EPUB / TXT / MD / HTML / RTF) ---
        # OCR runs on the CPU and only for languages with a trustworthy recognition model; elsewhere scanned pages
        # are reported as unreadable (see data/languages/*.toml, documents.ocr_rec_model)
        ocr_rec_model = get_language_pack().documents.ocr_rec_model
        ocr_engine = (RapidOcrEngine(str(settings.BASE_DIR / settings.DOC_OCR_MODEL_DIR), ocr_rec_model)
                      if ocr_rec_model else None)
        converted_document_repo = ConvertedDocumentRepository(db)
        conversion_api = DocumentConversionAPI(
            repository=converted_document_repo, storage_api=storage_api, pdf_reader=PdfiumReader(),
            markdown_converter=MarkItDownConverter(), ocr_engine=ocr_engine,
            layout_extractor=PdfplumberLayoutExtractor(), text_decoder=CharsetTextDecoder(),
            rtf_reader=StripRtfReader()
        )
        structuring_api = DocumentStructuringAPI()

        # --- Features: Visual Intelligence ---
        cue_detector_adapter = QwenDetectorAdapter()
        visual_cue_api = VisualCueDetectionAPI(orchestrator=orchestrator, adapter=cue_detector_adapter,
                                               repository=contextual_repo)

        frame_repo = FrameExtractionRepository(db)
        ffmpeg_ext_adapter = FrameFFmpegAdapter()
        # noinspection PyTypeChecker
        frame_extraction_api = FrameExtractionAPI(
            repository=frame_repo, ffmpeg_adapter=typing.cast('typing.Any', ffmpeg_ext_adapter),  # type: ignore
            storage_api=storage_api, quality_filter=QualityFilter(), deduplicator=FrameDeduplicator()
        )

        visual_analysis_repo = VisualAnalysisRepository(db)
        vlm_adapter = QwenVLMAdapter()
        visual_analysis_api = VisualAnalysisAPI(repository=visual_analysis_repo, vlm_adapter=vlm_adapter,
                                                storage_api=storage_api)

        visual_hallucination_repo = VisualHallucinationRepository(db)
        visual_hallucination_adapter = QwenHallucinationAdapter()
        visual_hallucination_api = VisualHallucinationCorrectionAPI(
            repository=visual_hallucination_repo, adapter=visual_hallucination_adapter,
            contextual_repo=contextual_repo, visual_analysis_repo=visual_analysis_repo, orchestrator=orchestrator
        )

        visual_synthesis_repo = VisualSynthesisRepository(db)
        visual_synthesis_adapter = VisualSLMAdapter()
        visual_synthesis_api = VisualSynthesisAPI(
            repository=visual_synthesis_repo, orchestrator=orchestrator,
            slm_adapter=visual_synthesis_adapter, visual_analysis_repo=visual_analysis_repo,
            hallucination_repo=visual_hallucination_repo
        )

        # --- Features: Unification & Delivery ---
        context_unification_repo = ContextUnificationRepository(db)
        unification_api = UnificationAPI(repository=context_unification_repo)

        clip_repo = VideoClipRepository(db)
        ffmpeg_video_adapter = ClipFFmpegAdapter(timeout_seconds=60)
        clip_extractor_api = ClipExtractorAPI(ffmpeg_adapter=ffmpeg_video_adapter, repository=clip_repo,
                                              storage_api=storage_api)
        compaction_api = CompactionAPI(transcoder=FFmpegTranscoder(), storage_api=storage_api)

        rag_repo = PostgresRagRepository(db)
        hf_embedder = kit.hf_embedder
        rag_storage_service = RAGStorageService(rag_repo=rag_repo, orchestrator=orchestrator, embedder=hf_embedder,
                                                profile_api=source_profile_api)

        # --- Feature: Live Inference (RAG & Scrubber & QA Generation) ---
        search_repo = PostgresSearchRepository(db)
        prompt_adapter = kit.prompt_adapter
        retrieval_api = RetrievalAPI(orchestrator=orchestrator, embedding_adapter=prompt_adapter,
                                     search_repo=search_repo)

        reranker_adapter = kit.reranker_adapter
        rerank_api = RerankAPI(orchestrator=orchestrator, adapter=reranker_adapter)

        scrubber_adapter = kit.scrubber_adapter
        scrubber_api = RetrievalScrubberAPI(adapter=scrubber_adapter, orchestrator=orchestrator)

        qa_adapter = kit.qa_adapter
        qa_api = QAGenerationAPI(adapter=qa_adapter, orchestrator=orchestrator)

        # --- Feature: Reasoned Answer (Reasoner + Session Memory) ---
        reasoner_adapter = kit.reasoner_adapter
        reasoning_api = ReasoningAPI(adapter=reasoner_adapter, orchestrator=orchestrator,
                                     rewrite_manifest=qa_api.manifest, rewrite_loader=qa_adapter)

        session_memory_repo = SessionMemoryRepository(db)
        session_memory_api = SessionMemoryAPI(session_memory_repo)

        # --- Feature: Deep Research Report ---
        # ONE adapter instance, handed to the API and to BOTH report phases as their IModelLoader.
        # That is what lets outline optimisation and every section write share a single residency of the
        # ~5.7 GB GGUF instead of reloading it between the planner and the writer roles. Constructing a
        # second adapter here would silently multiply a run's model-loading time.
        report_adapter = kit.report_adapter
        report_repo = PostgresReportRepository(db)
        report_file_store = (ReportFileStore(base_dir=reports_dir) if settings.REPORT_FILES_ENABLED
                             else NoReportFileStore())
        report_api = ReportAuthoringAPI(
            adapter=report_adapter,
            orchestrator=orchestrator,
            repository=report_repo,
            file_store=report_file_store,
        )

        # --- Orchestration: Common Batch Phases ---
        scan_phase = ScanPhase(job_manager, scanner)
        ingest_phase = IngestPhase(job_manager, storage_api)
        extract_audio_phase = ExtractAudioPhase(job_manager, audio_extractor)
        vad_phase = VadPhase(job_manager, vad_api, storage_api, async_service, vad_manifest, real_vad_adapter)
        domain_adaptation_phase = DomainAdaptationPhase(job_manager, domain_adaptation_api, audio_extractor, vad_repo)
        transcribe_phase = TranscribePhase(job_manager, transcription_api, audio_extractor, domain_repo, async_service,
                                           transcribe_manifest, real_transcribe_adapter, storage_api=storage_api)
        hallucination_correction_phase = HallucinationCorrectionPhase(job_manager, correction_api)
        diarize_phase = DiarizePhase(job_manager, diarization_api, audio_extractor, async_service, diarize_manifest,
                                     real_diarize_adapter)
        sentence_phase = SentenceReconstructionPhase(job_manager, reconstruction_api, transcription_api, async_service,
                                                     punctuation_manifest, real_punctuation_adapter)
        domain_phonetic_phase = DomainPhoneticCorrectionPhase(job_manager, phonetic_correction_api, sentence_repo,
                                                              domain_repo, async_service, phonetic_manifest,
                                                              real_phonetic_adapter)
        contextual_phase = ContextualRetrievalPhase(job_manager=job_manager, contextualizer_api=contextualizer_api,
                                                    phonetic_repo=phonetic_repo, async_model_service=async_service,
                                                    loader=real_slm_adapter)

        # --- Orchestration: Visual Batch Phases ---
        visual_cue_phase = VisualCueDetectionPhase(job_manager=job_manager, detection_api=visual_cue_api,
                                                   contextual_repo=contextual_repo, async_model_service=async_service,
                                                   loader=cue_detector_adapter)
        frame_extraction_phase = FrameExtractionPhase(job_manager, frame_extraction_api, contextual_repo, storage_api)
        visual_analysis_phase = VisualAnalysisPhase(job_manager=job_manager, analysis_api=visual_analysis_api,
                                                    contextual_repo=contextual_repo, frame_repo=frame_repo,
                                                    async_model_service=async_service, loader=vlm_adapter)
        visual_hallucination_correction_phase = VisualHallucinationCorrectionPhase(job_manager=job_manager,
                                                                                   correction_api=visual_hallucination_api,
                                                                                   async_model_service=async_service,
                                                                                   loader=visual_hallucination_adapter)
        visual_context_synthesis_phase = VisualContextSynthesisPhase(job_manager=job_manager,
                                                                     synthesis_api=visual_synthesis_api,
                                                                     contextual_repo=contextual_repo,
                                                                     async_model_service=async_service,
                                                                     loader=visual_synthesis_adapter)

        # --- Orchestration: Final Batch Phases ---
        context_unification_phase = ContextUnificationPhase(job_manager=job_manager, unification_api=unification_api,
                                                            contextual_repo=contextual_repo,
                                                            visual_synthesis_repo=visual_synthesis_repo)
        clip_extraction_phase = ClipExtractionPhase(job_manager=job_manager, extractor_api=clip_extractor_api,
                                                    unified_repo=context_unification_repo)
        storage_compaction_phase = StorageCompactionPhase(job_manager=job_manager, audio_extractor_api=audio_extractor,
                                                          compaction_api=compaction_api)
        rag_indexing_phase = RagIndexingPhase(job_manager=job_manager, rag_storage_service=rag_storage_service,
                                              unified_repo=context_unification_repo, async_model_service=async_service,
                                              loader=hf_embedder)

        # --- Orchestration: Live Inference Phases ---
        rag_retrieval_phase = RagRetrievalPhase(job_manager, retrieval_api, async_service, prompt_adapter)
        rag_reranking_phase = RagRerankingPhase(job_manager, rerank_api, async_service, reranker_adapter)
        retrieval_scrubber_phase = RetrievalScrubberPhase(job_manager, scrubber_api, async_service, scrubber_adapter)
        qa_generation_phase = QAGenerationPhase(job_manager, qa_api, async_service, qa_adapter)
        reasoner_phase = ReasonerPhase(job_manager, reasoning_api, async_service, reasoner_adapter)
        # Both report phases take the SAME adapter instance -- see the Deep Research Report feature block.
        research_scoping_phase = ResearchScopingPhase(job_manager, report_api, async_service, report_adapter)
        report_authoring_phase = ReportAuthoringPhase(job_manager, report_api, async_service, report_adapter)

        # --- Orchestration: Pipelines ---
        media_pipeline = BatchMediaPipeline(
            scan_phase=scan_phase, ingest_phase=ingest_phase, extract_audio_phase=extract_audio_phase,
            vad_phase=vad_phase, domain_adaptation_phase=domain_adaptation_phase, transcribe_phase=transcribe_phase,
            hallucination_correction_phase=hallucination_correction_phase, diarize_phase=diarize_phase,
            sentence_reconstruction_phase=sentence_phase, domain_phonetic_correction_phase=domain_phonetic_phase,
            contextual_retrieval_phase=contextual_phase, visual_cue_detection_phase=visual_cue_phase,
            frame_extraction_phase=frame_extraction_phase, visual_analysis_phase=visual_analysis_phase,
            visual_hallucination_correction_phase=visual_hallucination_correction_phase,
            visual_context_synthesis_phase=visual_context_synthesis_phase,
            context_unification_phase=context_unification_phase, clip_extraction_phase=clip_extraction_phase,
            rag_indexing_phase=rag_indexing_phase, storage_compaction_phase=storage_compaction_phase
        )

        document_conversion_phase = DocumentConversionPhase(job_manager=job_manager, conversion_api=conversion_api)
        document_contextualization_phase = DocumentContextualizationPhase(
            job_manager=job_manager, structuring_api=structuring_api, contextualizer_api=contextualizer_api,
            conversion_repo=converted_document_repo, async_model_service=async_service, loader=real_slm_adapter
        )
        document_pipeline = BatchDocumentPipeline(
            scan_phase=scan_phase, ingest_phase=ingest_phase, document_conversion_phase=document_conversion_phase,
            document_contextualization_phase=document_contextualization_phase,
            context_unification_phase=context_unification_phase, rag_indexing_phase=rag_indexing_phase
        )

        # --- Images: the same VLM adapter instance as visual analysis (one loader per model), and the document
        # feature's OCR to check the text the VLM reads ---
        image_description_api = ImageDescriptionAPI(
            repository=ImageDescriptionRepository(db), storage_api=storage_api,
            visual_api=visual_analysis_api, conversion_api=conversion_api
        )
        image_description_phase = ImageDescriptionPhase(
            job_manager=job_manager, image_api=image_description_api, visual_api=visual_analysis_api,
            contextualizer_api=contextualizer_api, async_model_service=async_service, loader=vlm_adapter
        )
        image_pipeline = BatchImagePipeline(
            scan_phase=scan_phase, ingest_phase=ingest_phase, image_description_phase=image_description_phase,
            context_unification_phase=context_unification_phase, rag_indexing_phase=rag_indexing_phase
        )

        audio_pipeline = BatchAudioPipeline(
            scan_phase=scan_phase, ingest_phase=ingest_phase, extract_audio_phase=extract_audio_phase,
            vad_phase=vad_phase,
            domain_adaptation_phase=domain_adaptation_phase, transcribe_phase=transcribe_phase,
            hallucination_correction_phase=hallucination_correction_phase, diarize_phase=diarize_phase,
            sentence_reconstruction_phase=sentence_phase, domain_phonetic_correction_phase=domain_phonetic_phase,
            contextual_retrieval_phase=contextual_phase, context_unification_phase=context_unification_phase,
            rag_indexing_phase=rag_indexing_phase, storage_compaction_phase=storage_compaction_phase
        )

        live_pipeline = LiveRetrievalPipeline(retrieval_phase=rag_retrieval_phase, reranking_phase=rag_reranking_phase)
        live_verified_pipeline = LiveVerifiedRetrievalPipeline(retrieval_phase=rag_retrieval_phase,
                                                               reranking_phase=rag_reranking_phase,
                                                               scrubber_phase=retrieval_scrubber_phase)
        scope_phase = SourceScopePhase(source_profile_api) if settings.SOURCE_SCOPE_ENABLED else None
        live_qa_pipeline = LiveQAPipeline(retrieval_phase=rag_retrieval_phase, reranking_phase=rag_reranking_phase,
                                          scrubber_phase=retrieval_scrubber_phase,
                                          qa_generation_phase=qa_generation_phase,
                                          reasoner_phase=reasoner_phase,
                                          scope_phase=scope_phase)

        live_reasoning_pipeline = LiveReasoningPipeline(
            reasoner_phase=reasoner_phase,
            retrieval_phase=rag_retrieval_phase,
            reranking_phase=rag_reranking_phase,
            scrubber_phase=retrieval_scrubber_phase,
            qa_generation_phase=qa_generation_phase,
            max_iterations=settings.REASONING_MAX_ITERATIONS,
            max_critique_retries=settings.REASONING_MAX_CRITIQUE_RETRIES,
            scope_phase=scope_phase,
        )

        research_report_pipeline = DeepResearchReportPipeline(
            retrieval_phase=rag_retrieval_phase,
            reranking_phase=rag_reranking_phase,
            scrubber_phase=retrieval_scrubber_phase,
            scoping_phase=research_scoping_phase,
            authoring_phase=report_authoring_phase,
            report_api=report_api,
            max_gather_rounds=settings.REPORT_MAX_GATHER_ROUNDS,
        )

        # --- Final Engine Assembly ---
        engine = IzvoriaEngine(
            async_model_service=async_service,
            media_pipeline=media_pipeline,
            audio_pipeline=audio_pipeline,
            live_pipeline=live_pipeline,
            live_verified_pipeline=live_verified_pipeline,
            live_qa_pipeline=live_qa_pipeline,
            storage_api=storage_api,
            live_reasoning_pipeline=live_reasoning_pipeline,
            session_memory_api=session_memory_api,
            retrieval_api=retrieval_api,
            research_report_pipeline=research_report_pipeline,
            report_api=report_api,
            document_pipeline=document_pipeline,
            image_pipeline=image_pipeline,
            search_history_api=SearchHistoryAPI(SearchHistoryRepository(db)),
            database=db,
            owns_model_service=owns_model_service,
            clip_extractor_api=clip_extractor_api,
            storage_compaction_phase=storage_compaction_phase,
            source_profile_api=source_profile_api,
            rag_storage_service=rag_storage_service,
            source_removal_api=SourceRemovalAPI(
                PostgresSourceRemovalRepository(db), vault_root=(FileManager(vault_dir) if vault_dir else FileManager()).base_path
            ),
            job_manager=job_manager,
        )

        logger.info("Izvoria Bootstrapper successfully constructed the Engine container.")
        return engine