# Path: tests/features/deep_research_report/utils/test_truncation.py

import pytest

from app.features.deep_research_report.utils.truncation import salvage_truncated_json, trim_to_last_sentence


class TestTrimToLastSentence:
    @pytest.mark.parametrize("text, expected", [
        # The half-written claim goes, with no citation yet: it never reaches the report
        ("Prep starts on the daily chart [Doc 3]. The profile then shows where val",
         "Prep starts on the daily chart [Doc 3]."),
        # A citation after the full stop belongs to the sentence before it
        ("Single prints are a reference. [Doc 7] Poor highs are a level that",
         "Single prints are a reference. [Doc 7]"),
        ("Two levels matter [Doc 1] [Doc 2]. And then", "Two levels matter [Doc 1] [Doc 2]."),
        ("Is it a defence? It may be [Doc 4]! Then the", "Is it a defence? It may be [Doc 4]!"),
        ("He said “it will break.” And the next", "He said “it will break.”"),
        ("First paragraph [Doc 1].\n\nSecond paragraph that never", "First paragraph [Doc 1]."),
        # A complete reply is left as it is
        ("All complete [Doc 2].", "All complete [Doc 2]."),
        # Nothing complete at all: nothing is kept
        ("A sentence that never ends", ""),
        ("", ""),
    ])
    def test_keeps_only_complete_sentences(self, text, expected):
        assert trim_to_last_sentence(text) == expected

    def test_a_decimal_point_is_not_a_sentence_end(self):
        assert trim_to_last_sentence("The level was 4.25 [Doc 1]. It broke at 4.3") == "The level was 4.25 [Doc 1]."


class TestSalvageTruncatedJson:
    def test_a_cut_off_list_keeps_the_elements_it_finished(self):
        raw = ('{"title": "Levels", "sections": [{"key": "s1", "title": "Prep"}, {"key": "s2", "title": "Pos'
               'itioning"}], "sub_questions": [{"section_key": "s1", "text": "how is the day prepared"}, '
               '{"section_key": "s2", "text": "who is trapp')

        parsed = salvage_truncated_json(raw)

        assert parsed["title"] == "Levels"
        assert [s["key"] for s in parsed["sections"]] == ["s1", "s2"]
        assert parsed["sub_questions"] == [{"section_key": "s1", "text": "how is the day prepared"}]

    def test_no_string_is_completed_by_guesswork(self):
        raw = '{"sections": [{"key": "s1", "title": "Prep"}, {"key": "s2", "title": "Positioning", "brief": "who is'

        parsed = salvage_truncated_json(raw)

        # The second section never closed, so none of it is invented, not even its finished key and title
        assert parsed == {"sections": [{"key": "s1", "title": "Prep"}]}

    def test_a_reply_that_closed_nothing_has_nothing_to_keep(self):
        assert salvage_truncated_json('{"sections": [{"key": "s1", "title": "Prep", "brief": "the routine fr') is None

    def test_a_complete_object_comes_back_whole(self):
        assert salvage_truncated_json('noise {"a": [1, 2], "b": {"c": "}"}} trailing') == {
            "a": [1, 2], "b": {"c": "}"}}

    def test_braces_inside_strings_do_not_count(self):
        raw = '{"sections": [{"key": "s1", "title": "a } tricky ] title"}, {"key": "s2", "ti'

        assert salvage_truncated_json(raw) == {"sections": [{"key": "s1", "title": "a } tricky ] title"}]}

    @pytest.mark.parametrize("raw", ["", "no json here", '{"key": "never closed'])
    def test_nothing_salvageable_is_none(self, raw):
        assert salvage_truncated_json(raw) is None
