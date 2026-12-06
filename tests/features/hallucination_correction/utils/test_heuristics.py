# Canvas: test_correction_heuristics_v1
# Path: tests/features/hallucination_correction/utils/test_heuristics.py

import uuid
import pytest

from app.features.transcription.domain.entities import TranscriptSegment
from app.features.vad.domain.entities import VadMap, VadSegment
from app.features.hallucination_correction.domain.entities import CorrectionConfig, LANGUAGE_NEUTRAL_BLACKLIST
from app.features.hallucination_correction.utils.heuristics import CorrectionHeuristicsEngine
from app.features.hallucination_correction.exceptions.validation import CorruptSegmentDataError


class TestCorrectionHeuristicsEngine:
    @pytest.fixture
    def config(self):
        # The blacklist CorrectionAPI builds for an English appliance: the en pack's phrases plus the neutral ones
        return CorrectionConfig(blacklist_patterns=[
            r"(?i)(subscribe|like and subscribe|thank you for watching)",
            r"(?i)(amara\.org|subtitles by)",
            *LANGUAGE_NEUTRAL_BLACKLIST,
        ])

    @pytest.fixture
    def vad_map(self):
        # Human speaking from 1.0s to 3.0s, and 5.0s to 6.0s
        return VadMap(
            source_id=uuid.uuid4(),
            segments=[
                VadSegment(start_sec=1.0, end_sec=3.0, confidence=0.9),
                VadSegment(start_sec=5.0, end_sec=6.0, confidence=0.9)
            ]
        )

    def test_evaluate_segment_survives_gauntlet(self, vad_map, config):
        """Valid segment inside a VAD block with good metadata."""
        segment = TranscriptSegment(
            start_sec=1.5,
            end_sec=2.5,
            text="Hello world.",
            no_speech_prob=0.1,
            avg_logprob=-0.2,
            compression_ratio=1.2
        )
        is_hallucination, reason = CorrectionHeuristicsEngine.evaluate_segment(segment, vad_map, config)
        assert is_hallucination is False
        assert reason == ""

    def test_evaluate_segment_corrupt_timestamps(self, vad_map, config):
        """Raises error if math is impossible."""
        segment = TranscriptSegment(start_sec=2.0, end_sec=1.0, text="Bad math")
        with pytest.raises(CorruptSegmentDataError):
            CorrectionHeuristicsEngine.evaluate_segment(segment, vad_map, config)

    def test_zero_length_piece_inside_speech_is_kept(self, vad_map, config):
        """A one-word piece the diarization aligner split off, timed as an instant, inside speech."""
        segment = TranscriptSegment(start_sec=2.0, end_sec=2.0, text="Right.")
        assert CorrectionHeuristicsEngine.evaluate_segment(segment, vad_map, config) == (False, "")

    def test_zero_length_piece_in_silence_is_removed(self, vad_map, config):
        segment = TranscriptSegment(start_sec=4.0, end_sec=4.0, text="Right.")
        assert CorrectionHeuristicsEngine.evaluate_segment(segment, vad_map, config) == (True, "vad")

    def test_zero_length_piece_still_goes_through_the_blacklist(self, vad_map, config):
        segment = TranscriptSegment(start_sec=2.0, end_sec=2.0, text="Subscribe")
        assert CorrectionHeuristicsEngine.evaluate_segment(segment, vad_map, config) == (True, "regex")

    def test_evaluate_segment_fails_vad_intersection(self, vad_map, config):
        """Segment falls completely inside the dead air gap (3.0s to 5.0s)."""
        segment = TranscriptSegment(start_sec=3.5, end_sec=4.5, text="I am a ghost.")
        is_hallucination, reason = CorrectionHeuristicsEngine.evaluate_segment(segment, vad_map, config)
        assert is_hallucination is True
        assert reason == "vad"

    def test_evaluate_segment_fails_likely_silence_with_low_logprob(self, vad_map, config):
        """Whisper admits it is likely silence AND the decode was low-confidence (Whisper's own silence rule)."""
        segment = TranscriptSegment(start_sec=1.5, end_sec=2.5, text="...", no_speech_prob=0.99, avg_logprob=-1.5)
        is_hallucination, reason = CorrectionHeuristicsEngine.evaluate_segment(segment, vad_map, config)
        assert is_hallucination is True
        assert reason == "metadata"

    def test_evaluate_segment_fails_repetition_loop_with_low_logprob(self, vad_map, config):
        """Whisper stuck in a low-confidence stutter loop."""
        segment = TranscriptSegment(start_sec=1.5, end_sec=2.5, text="Thank you thank you thank you",
                                    compression_ratio=3.5, avg_logprob=-1.2)
        is_hallucination, reason = CorrectionHeuristicsEngine.evaluate_segment(segment, vad_map, config)
        assert is_hallucination is True
        assert reason == "metadata"

    @pytest.mark.parametrize("metadata", [
        {"no_speech_prob": 0.99},
        {"avg_logprob": -1.8},
        {"compression_ratio": 3.5},
        {"no_speech_prob": 0.99, "compression_ratio": 3.5},
    ])
    def test_single_confidence_signal_does_not_delete_real_speech(self, vad_map, config, metadata):
        """Accented or jargon-heavy real speech often trips one signal; it must survive (flagged, not deleted)."""
        segment = TranscriptSegment(start_sec=1.5, end_sec=2.5, text="The echocardiogram was clear.", **metadata)

        is_hallucination, reason = CorrectionHeuristicsEngine.evaluate_segment(segment, vad_map, config)

        assert (is_hallucination, reason) == (False, "")
        assert CorrectionHeuristicsEngine.is_low_confidence(segment, config) is True

    def test_confident_segment_is_not_low_confidence(self, config):
        segment = TranscriptSegment(start_sec=1.5, end_sec=2.5, text="Clear.", no_speech_prob=0.1,
                                    avg_logprob=-0.2, compression_ratio=1.1)
        assert CorrectionHeuristicsEngine.is_low_confidence(segment, config) is False

    @pytest.mark.parametrize("bad_text", [
        "Please like and subscribe to my channel.",
        "Subtitles by Amara.org",
        "[Music]",
        "MBC Network"
    ])
    def test_evaluate_segment_fails_regex(self, vad_map, config, bad_text):
        """Matches global blacklisted training data leakage."""
        segment = TranscriptSegment(start_sec=1.5, end_sec=2.5, text=bad_text)
        is_hallucination, reason = CorrectionHeuristicsEngine.evaluate_segment(segment, vad_map, config)
        assert is_hallucination is True
        assert reason == "regex"