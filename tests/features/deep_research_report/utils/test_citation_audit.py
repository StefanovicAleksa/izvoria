# Path: tests/features/deep_research_report/utils/test_citation_audit.py

import pytest

from app.features.deep_research_report.domain.entities import CitationVerdict
from app.features.deep_research_report.utils.citation_audit import (
    apply_verdicts, numbered_sentences, sentence_count, split_for_audit,
)


def _audit(text, verdicts, allowed=range(1, 200)):
    return apply_verdicts(split_for_audit(text), verdicts, allowed)


class TestSplitForAudit:
    @pytest.mark.parametrize("text", [
        "One [Doc 1]. Two [Doc 2].",
        "Para one [Doc 1].\n\nPara two. [Doc 2] Still two [Doc 3].",
        "**Single Prints**\n*   First [Doc 1].\n*   Second [Doc 2].\n1. Third [Doc 3].",
        "## Heading\n| a | b |\n| --- | --- |\n---\nText without an end",
    ])
    def test_joining_the_segments_gives_the_text_back_exactly(self, text):
        assert "".join(s.text for s in split_for_audit(text)) == text

    def test_only_prose_is_numbered_never_headings_tables_or_list_markers(self):
        text = "## Levels\n**Value area**\n*   It holds 70 percent [Doc 1]. It attracts price [Doc 2].\n| a | b |"

        assert numbered_sentences(split_for_audit(text)) == (
            "S1: It holds 70 percent [Doc 1].\nS2: It attracts price [Doc 2].")

    def test_a_citation_after_the_full_stop_stays_with_its_sentence(self):
        segments = split_for_audit("A claim. [Doc 7] Next claim [Doc 8].")

        assert numbered_sentences(segments) == "S1: A claim. [Doc 7]\nS2: Next claim [Doc 8]."
        assert sentence_count(segments) == 2


class TestApplyVerdicts:
    def test_a_claim_cited_to_the_wrong_excerpt_is_re_cited_to_the_one_that_states_it(self):
        """The 2026-12-06 summary credited the line in the sand to the VWAP unit (Doc 107); Day 5 (Doc 100) says it."""
        outcome = _audit("The line in the sand is drawn from single prints and ledges [Doc 107].",
                         {1: CitationVerdict(claim=True, supported_by=(100,))})

        assert outcome.text == "The line in the sand is drawn from single prints and ledges [Doc 100]."
        assert outcome.recited == 1 and outcome.removed == []

    def test_a_claim_no_excerpt_states_is_removed_and_reported(self):
        outcome = _audit("Value holds 70 percent [Doc 1]. Single prints form in a narrow range [Doc 18].",
                         {1: CitationVerdict(claim=True, supported_by=(1,)),
                          2: CitationVerdict(claim=True, supported_by=())})

        assert outcome.text == "Value holds 70 percent [Doc 1]."
        assert outcome.removed == ["Single prints form in a narrow range [Doc 18]."]

    def test_an_uncited_claim_that_an_excerpt_states_gains_its_citation(self):
        outcome = _audit("Overnight traders are weaker.", {1: CitationVerdict(claim=True, supported_by=(37,))})

        assert outcome.text == "Overnight traders are weaker [Doc 37]."

    def test_an_uncited_claim_nothing_states_is_removed(self):
        assert _audit("Stops go above the overnight high.", {1: CitationVerdict(claim=True)}).text == ""

    def test_a_sentence_that_is_not_a_claim_is_kept_as_written(self):
        text = "This section explains value. The excerpts do not cover the footprint."
        verdicts = {1: CitationVerdict(claim=False), 2: CitationVerdict(claim=False)}

        assert _audit(text, verdicts).text == text

    def test_an_unjudged_sentence_is_kept_as_written(self):
        """The audit can only remove what it judged: a cut-off reply leaves the rest as the writer wrote it."""
        assert _audit("A [Doc 1]. B [Doc 2].", {1: CitationVerdict(claim=True, supported_by=(1,))}).text == \
            "A [Doc 1]. B [Doc 2]."

    def test_support_from_a_document_the_text_may_not_cite_does_not_count(self):
        outcome = _audit("A claim [Doc 1].", {1: CitationVerdict(claim=True, supported_by=(99,))}, allowed=[1, 2])

        assert outcome.text == "" and outcome.removed == ["A claim [Doc 1]."]

    def test_several_supporting_excerpts_are_all_cited_before_the_full_stop(self):
        outcome = _audit("Price returns to value. [Doc 9]", {1: CitationVerdict(claim=True, supported_by=(1, 3))})

        assert outcome.text == "Price returns to value [Doc 1][Doc 3]."

    def test_a_bullet_that_loses_its_only_claim_goes_and_the_list_stays_intact(self):
        text = "**Points**\n*   Kept [Doc 1].\n*   Removed [Doc 2].\n*   Also kept [Doc 3]."
        verdicts = {1: CitationVerdict(claim=True, supported_by=(1,)), 2: CitationVerdict(claim=True),
                    3: CitationVerdict(claim=True, supported_by=(3,))}

        assert _audit(text, verdicts).text == "**Points**\n*   Kept [Doc 1].\n*   Also kept [Doc 3]."

    @pytest.mark.parametrize("removed, expected", [
        (1, "*   B [Doc 2]. C [Doc 3]."),
        (2, "*   A [Doc 1]. C [Doc 3]."),
        (3, "*   A [Doc 1]. B [Doc 2]."),
    ])
    def test_removing_a_sentence_leaves_no_stray_spaces(self, removed, expected):
        verdicts = {n: CitationVerdict(claim=True, supported_by=() if n == removed else (n,)) for n in (1, 2, 3)}

        assert _audit("*   A [Doc 1]. B [Doc 2]. C [Doc 3].", verdicts).text == expected

    def test_a_paragraph_that_loses_everything_leaves_no_blank_gap(self):
        text = "First [Doc 1].\n\nGone [Doc 2].\n\nLast [Doc 3]."
        verdicts = {1: CitationVerdict(claim=True, supported_by=(1,)), 2: CitationVerdict(claim=True),
                    3: CitationVerdict(claim=True, supported_by=(3,))}

        assert _audit(text, verdicts).text == "First [Doc 1].\n\nLast [Doc 3]."


class TestVerifyQuotes:
    """The model judges; the quote check holds its judgement to the source text."""

    EXCERPTS = {
        100: "[speaker_0 @ 00:29:10]: So first up, where does direction change? This is what I call a line in the "
             "sand. If you pass this line, I have zero interest in buying.",
        107: "[speaker_0 @ 00:01:00]: VWAP is a volume weighted average price. Above it is good value for sellers.",
    }

    def _check(self, docs, quotes):
        from app.features.deep_research_report.utils.citation_audit import verify_quotes
        verdicts = {1: CitationVerdict(claim=True, supported_by=tuple(docs), quotes=tuple(quotes))}
        return verify_quotes(verdicts, self.EXCERPTS)[1].supported_by

    def test_a_quote_really_in_the_cited_excerpt_vouches_for_it(self):
        assert self._check([100], ["This is what I call a line in the sand"]) == (100,)

    def test_a_quote_attributed_to_the_wrong_excerpt_does_not(self):
        """The VWAP unit cannot be credited with the line in the sand, however confident the verdict."""
        assert self._check([107], ["This is what I call a line in the sand"]) == ()

    def test_a_made_up_quote_does_not(self):
        assert self._check([100], ["the line in the sand is drawn at the weekly VWAP"]) == ()

    def test_small_copying_differences_are_tolerated(self):
        """Speaker tags, case, punctuation and a dropped filler word must not fail a faithful quote."""
        assert self._check([100], ["if you pass this line I have zero interest in buying"]) == (100,)
        assert self._check([100], ["so, first up where does direction change"]) == (100,)

    def test_a_quote_too_short_to_vouch_for_anything_does_not(self):
        assert self._check([100], ["line in the sand"]) == ()

    def test_at_most_three_citations_survive(self):
        from app.features.deep_research_report.utils.citation_audit import verify_quotes
        excerpts = {n: "the market returns to value after a probe away from it" for n in range(1, 6)}
        verdict = CitationVerdict(claim=True, supported_by=(1, 2, 3, 4, 5),
                                  quotes=("the market returns to value after a probe",) * 5)

        assert verify_quotes({1: verdict}, excerpts)[1].supported_by == (1, 2, 3)

    def test_a_sentence_that_is_not_a_claim_passes_untouched(self):
        from app.features.deep_research_report.utils.citation_audit import verify_quotes
        verdict = CitationVerdict(claim=False)

        assert verify_quotes({1: verdict}, self.EXCERPTS) == {1: verdict}
