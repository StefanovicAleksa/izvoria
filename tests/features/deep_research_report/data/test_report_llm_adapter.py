# Path: tests/features/deep_research_report/data/test_report_llm_adapter.py

import json
import uuid
from unittest.mock import MagicMock, patch

import pytest

from app.core.model_manager.domain.entities import LoadedModel, ModelManifest
from app.core.model_manager.domain.enums import ModelType
from app.features.deep_research_report.data.report_llm_adapter import LlamaCppReportAdapter
from app.features.deep_research_report.domain.entities import (
    CorpusDigest, IndexedSource, OutlineSection, ResearchPlan,
)
from app.features.deep_research_report.exceptions.pipeline import JSONPlanParseError


@pytest.fixture
def adapter():
    return LlamaCppReportAdapter()


@pytest.fixture
def model():
    llm = MagicMock()
    llm.n_ctx.return_value = 131072
    llm.tokenize.return_value = [0] * 10
    return LoadedModel(
        manifest=ModelManifest(
            model_type=ModelType.REPORT_AUTHORING, model_path="models/x.gguf", required_vram_mb=1.0
        ),
        model_instance=llm,
    )


def _reply(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


def _messages(mock_chat, call_index: int = -1):
    """chat_completion(llm, messages, ...) passes messages positionally."""
    return mock_chat.call_args_list[call_index].args[1]


def _corpus() -> CorpusDigest:
    return CorpusDigest(
        indexed_source_count=2,
        indexed_chunk_count=40,
        sources=[
            IndexedSource(source_id=uuid.uuid4(), name="Deposition", chunk_count=30,
                          first_start_sec=0, last_end_sec=3600),
            IndexedSource(source_id=uuid.uuid4(), name="Interview", chunk_count=10),
        ],
        sample_digests=["[SPEAKER_00 @ 00:00:01]: The bag was sealed."],
    )


class TestLifecycle:
    def test_load_raises_when_the_weights_are_missing(self, adapter):
        manifest = ModelManifest(
            model_type=ModelType.REPORT_AUTHORING, model_path="models/nope.gguf", required_vram_mb=1.0
        )

        with pytest.raises(Exception) as excinfo:
            adapter.load(manifest)

        assert "missing" in str(excinfo.value).lower()

    def test_unload_closes_the_model_and_nulls_the_instance(self, adapter, model):
        instance = model.model_instance

        assert adapter.unload(model) is True
        instance.close.assert_called_once()
        assert model.model_instance is None

    def test_unload_tolerates_an_already_unloaded_model(self, adapter, model):
        model.model_instance = None

        assert adapter.unload(model) is True


class TestSectionTokenBudget:
    def test_budget_is_capped_by_the_evidence_setting_not_by_the_window(self, adapter, model, monkeypatch):
        """
        The window is 128K, but prefill is what costs wall-clock time. A section allowed to fill the
        window would make an eight-section report take hours.
        """
        from app.core.config import settings
        monkeypatch.setattr(settings, "REPORT_SECTION_EVIDENCE_TOKENS", 8000)
        section = OutlineSection(key="s1", title="T", order_index=0)

        budget = adapter.get_section_token_budget(model, section, "topic")

        assert budget == 8000

    def test_budget_never_goes_negative(self, adapter, model, monkeypatch):
        model.model_instance.n_ctx.return_value = 8
        model.model_instance.tokenize.return_value = [0] * 100_000
        section = OutlineSection(key="s1", title="T", order_index=0)

        assert adapter.get_section_token_budget(model, section, "topic") == 0


class TestScope:
    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_parses_a_plan_and_links_sub_questions_to_sections(self, mock_chat, adapter, model):
        mock_chat.return_value = _reply(json.dumps({
            "scope_note": "Covers handling and storage.",
            "sections": [
                {"key": "s1", "title": "Handling", "brief": "How it was handled."},
                {"key": "s2", "title": "Storage", "brief": "Where it was kept."},
            ],
            "sub_questions": [
                {"section_key": "s1", "text": "Who sealed the bag?"},
                {"section_key": "s2", "text": "Where was it stored?"},
            ],
        }))

        plan = adapter.scope(model, "Chain of custody", _corpus())

        assert plan.topic == "Chain of custody"
        assert plan.scope_note == "Covers handling and storage."
        assert [s.key for s in plan.sections] == ["s1", "s2"]
        assert len(plan.sections[0].sub_question_ids) == 1
        assert plan.revision == 1

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_the_proposed_title_is_kept_tidied_and_the_request_stays_the_topic(self, mock_chat, adapter, model):
        mock_chat.return_value = _reply(json.dumps({
            "title": '"Supply, Demand and Price Elasticity."',
            "sections": [{"key": "s1", "title": "Handling"}],
        }))

        plan = adapter.scope(model, "create a report on microeconomics", _corpus())

        assert plan.title == "Supply, Demand and Price Elasticity"
        assert plan.topic == "create a report on microeconomics"

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_a_plan_without_a_title_falls_back_to_its_request(self, mock_chat, adapter, model):
        mock_chat.return_value = _reply(json.dumps({"sections": [{"key": "s1", "title": "Handling"}]}))

        plan = adapter.scope(model, "Chain of custody", _corpus())

        assert (plan.title, plan.display_title) == ("", "Chain of custody")

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_the_corpus_overview_and_real_excerpts_reach_the_prompt(self, mock_chat, adapter, model):
        """
        The grounding checkpoint: the planner sees real source names and real transcript, so it cannot
        propose a section about material this archive does not contain.
        """
        mock_chat.return_value = _reply(json.dumps({"sections": [{"key": "s1", "title": "T"}]}))

        adapter.scope(model, "Chain of custody", _corpus())

        user_content = _messages(mock_chat)[1]["content"]
        assert "Deposition" in user_content
        assert "Interview" in user_content
        assert "The bag was sealed." in user_content

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_a_sub_question_aimed_at_an_unknown_section_is_reattached_not_dropped(
            self, mock_chat, adapter, model
    ):
        mock_chat.return_value = _reply(json.dumps({
            "sections": [{"key": "s1", "title": "Handling"}],
            "sub_questions": [{"section_key": "s9", "text": "Who sealed it?"}],
        }))

        plan = adapter.scope(model, "topic", _corpus())

        assert plan.sub_questions[0].section_key == "s1"

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_no_sections_fails_closed(self, mock_chat, adapter, model):
        """
        There is no safe default outline. Inventing one would put the user's approval on a plan the
        corpus was never consulted about.
        """
        mock_chat.return_value = _reply(json.dumps({"sections": []}))

        with pytest.raises(JSONPlanParseError):
            adapter.scope(model, "topic", _corpus())

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_unparseable_json_fails_closed(self, mock_chat, adapter, model):
        mock_chat.return_value = _reply("I think the outline should be about...")

        with pytest.raises(JSONPlanParseError):
            adapter.scope(model, "topic", _corpus())

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_sections_without_titles_are_skipped(self, mock_chat, adapter, model):
        mock_chat.return_value = _reply(json.dumps({
            "sections": [{"key": "s1", "title": "  "}, {"key": "s2", "title": "Storage"}],
        }))

        plan = adapter.scope(model, "topic", _corpus())

        assert [s.title for s in plan.sections] == ["Storage"]

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_respects_the_section_and_sub_question_caps(self, mock_chat, adapter, model, monkeypatch):
        from app.core.config import settings
        monkeypatch.setattr(settings, "REPORT_MAX_SECTIONS", 2)
        monkeypatch.setattr(settings, "REPORT_MAX_SUB_QUESTIONS", 3)
        mock_chat.return_value = _reply(json.dumps({
            "sections": [{"key": f"s{i}", "title": f"T{i}"} for i in range(6)],
            "sub_questions": [{"section_key": "s0", "text": f"q{i}"} for i in range(10)],
        }))

        plan = adapter.scope(model, "topic", _corpus())

        assert len(plan.sections) == 2
        assert len(plan.sub_questions) == 3


class TestOptimizeOutline:
    def _plan(self):
        return ResearchPlan(
            report_id=uuid.uuid4(),
            topic="Chain of custody",
            sections=[
                OutlineSection(key="s1", title="Handling", order_index=0),
                OutlineSection(key="s2", title="Storage", order_index=1),
                OutlineSection(key="s3", title="Transfers", order_index=2),
            ],
        )

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_assigns_doc_numbers_and_applies_the_models_ordering(self, mock_chat, adapter, model):
        mock_chat.return_value = _reply(json.dumps({"sections": [
            {"key": "s3", "doc_numbers": [5, 2]},
            {"key": "s1", "doc_numbers": [1]},
        ]}))

        assignment = adapter.optimize_outline(model, self._plan(), "index")
        sections = assignment.sections

        assert [s.key for s in sections[:2]] == ["s3", "s1"]
        assert sections[0].evidence_doc_numbers == [2, 5]
        assert [s.order_index for s in sections] == [0, 1, 2]

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_a_section_the_model_omitted_is_kept_with_no_evidence_not_deleted(
            self, mock_chat, adapter, model
    ):
        """
        Dropping a section the user approved without telling them would quietly change the report they
        signed off on. It becomes 'not covered' instead.
        """
        mock_chat.return_value = _reply(json.dumps({"sections": [{"key": "s1", "doc_numbers": [1]}]}))

        sections = adapter.optimize_outline(model, self._plan(), "index").sections

        assert {s.key for s in sections} == {"s1", "s2", "s3"}
        assert [s.evidence_doc_numbers for s in sections if s.key == "s2"] == [[]]

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_invented_section_keys_are_ignored(self, mock_chat, adapter, model):
        mock_chat.return_value = _reply(json.dumps({"sections": [
            {"key": "s99", "doc_numbers": [1]}, {"key": "s1", "doc_numbers": [2]},
        ]}))

        sections = adapter.optimize_outline(model, self._plan(), "index").sections

        assert "s99" not in {s.key for s in sections}

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_duplicate_and_non_positive_doc_numbers_are_cleaned(self, mock_chat, adapter, model):
        mock_chat.return_value = _reply(json.dumps({"sections": [
            {"key": "s1", "doc_numbers": [3, 3, 1, 0, -2]},
        ]}))

        sections = adapter.optimize_outline(model, self._plan(), "index").sections

        assert sections[0].evidence_doc_numbers == [1, 3]


    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_follow_ups_are_kept_only_for_sections_that_got_nothing(self, mock_chat, adapter, model):
        """
        A follow-up aimed at a covered section would spend a whole extra gathering round searching for
        evidence the report already has.
        """
        mock_chat.return_value = _reply(json.dumps({
            "sections": [{"key": "s1", "doc_numbers": [1]}, {"key": "s2", "doc_numbers": []}],
            "follow_up_questions": [
                {"section_key": "s1", "text": "already covered"},
                {"section_key": "s2", "text": "re-worded query"},
                {"section_key": "s9", "text": "invented section"},
            ],
        }))

        assignment = adapter.optimize_outline(model, self._plan(), "index")

        assert [(f.section_key, f.text) for f in assignment.follow_ups] == [("s2", "re-worded query")]

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_uncovered_exposes_exactly_the_sections_with_no_evidence(self, mock_chat, adapter, model):
        mock_chat.return_value = _reply(json.dumps({
            "sections": [{"key": "s1", "doc_numbers": [1]}, {"key": "s2", "doc_numbers": []}],
        }))

        assignment = adapter.optimize_outline(model, self._plan(), "index")

        assert {s.key for s in assignment.uncovered} == {"s2", "s3"}


class TestOutlineReplyBudget:
    """The outline reply lists document numbers per section, so it gets its own budget, and a cut-off says so."""

    @staticmethod
    def _plan():
        return ResearchPlan(report_id=uuid.uuid4(), topic="t",
                            sections=[OutlineSection(key="s1", title="A", order_index=0)])

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_the_outline_pass_uses_its_own_budget(self, mock_chat, adapter, model):
        from app.core.config import settings
        mock_chat.return_value = _reply(json.dumps({"sections": [{"key": "s1", "title": "A", "doc_numbers": [1]}]}))

        adapter.optimize_outline(model, self._plan(), "[Doc 1] ...", "")

        assert mock_chat.call_args.kwargs["max_tokens"] == settings.REPORT_OUTLINE_MAX_TOKENS
        assert settings.REPORT_OUTLINE_MAX_TOKENS > settings.REPORT_PLAN_MAX_TOKENS

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_a_reply_cut_off_at_the_budget_is_named_as_such(self, mock_chat, adapter, model):
        mock_chat.return_value = {"choices": [{
            "message": {"content": '{"sections": [{"key": "s1", "title": "A", "doc_numbers": [1, 2, 3, 4, 5'},
            "finish_reason": "length",
        }]}

        with pytest.raises(JSONPlanParseError, match="cut off at max_tokens"):
            adapter.optimize_outline(model, self._plan(), "[Doc 1] ...", "")


class TestWriteSection:
    def _section(self):
        return OutlineSection(key="s1", title="Handling", order_index=0, brief="How it was handled.")

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_returns_a_cited_draft_without_retrying(self, mock_chat, adapter, model):
        mock_chat.return_value = _reply("The bag was sealed [Doc 1].")

        body = adapter.write_section(model, "topic", self._section(), "evidence", [1], "outline")

        assert body == "The bag was sealed [Doc 1]."
        assert mock_chat.call_count == 1

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_an_uncited_draft_is_re_prompted_once_in_the_same_acquisition(self, mock_chat, adapter, model):
        """
        An uncited draft is more often a formatting lapse than a genuine absence of evidence, and one
        extra generation is far cheaper than discarding a section the corpus could support.
        """
        mock_chat.side_effect = [
            _reply("The bag was sealed."),
            _reply("The bag was sealed [Doc 1]."),
        ]

        body = adapter.write_section(model, "topic", self._section(), "evidence", [1], "outline")

        assert body == "The bag was sealed [Doc 1]."
        assert mock_chat.call_count == 2
        retry_messages = _messages(mock_chat)
        assert retry_messages[-2]["role"] == "assistant"
        assert "cites no sources" in retry_messages[-1]["content"]

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_an_explicit_no_evidence_reply_is_not_retried(self, mock_chat, adapter, model):
        mock_chat.return_value = _reply("NO_EVIDENCE")

        body = adapter.write_section(model, "topic", self._section(), "", [], "outline")

        assert body == "NO_EVIDENCE"
        assert mock_chat.call_count == 1

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_the_allowed_doc_numbers_are_stated_in_the_prompt(self, mock_chat, adapter, model):
        mock_chat.return_value = _reply("x [Doc 7].")

        adapter.write_section(model, "topic", self._section(), "evidence", [7, 12], "outline")

        content = _messages(mock_chat)[1]["content"]
        assert "[Doc 7], [Doc 12]" in content

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_only_this_sections_evidence_reaches_the_prompt(self, mock_chat, adapter, model):
        """Pruning is what keeps peak context max-over-sections rather than the sum of them."""
        mock_chat.return_value = _reply("x [Doc 1].")

        adapter.write_section(model, "topic", self._section(), "ONLY THIS SECTION", [1], "outline")

        content = _messages(mock_chat)[1]["content"]
        assert "ONLY THIS SECTION" in content


class TestWriteSummary:
    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_writes_from_section_prose_and_states_the_allowed_numbers(self, mock_chat, adapter, model):
        mock_chat.return_value = _reply("Custody held [Doc 1].")

        summary = adapter.write_summary(model, "topic", "## Handling\nSealed [Doc 1].", [1, 3])

        assert summary == "Custody held [Doc 1]."
        content = _messages(mock_chat)[1]["content"]
        assert "## Handling" in content
        assert "[Doc 1], [Doc 3]" in content


class TestReportLanguage:
    """A report on a Serbian archive is planned, written and summarised in Serbian; NO_EVIDENCE stays a keyword."""

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_section_and_retry_prompts_ask_for_serbian(self, mock_chat, adapter, model, appliance_language):
        appliance_language("sr")
        mock_chat.side_effect = [_reply("Kesa je zapečaćena."), _reply("Kesa je zapečaćena [Doc 1].")]

        adapter.write_section(model, "tema", OutlineSection(key="s1", title="Rukovanje", order_index=0, brief="b"),
                              "evidence", [1], "outline")

        first, retry = _messages(mock_chat, 0), _messages(mock_chat, 1)
        assert "in Serbian, using the Latin script" in first[0]["content"]
        assert "such as NO_EVIDENCE" in first[0]["content"]
        assert "in Serbian" in retry[-1]["content"]

    @patch("app.features.deep_research_report.data.report_llm_adapter.chat_completion")
    def test_english_plan_prompt_is_unchanged(self, mock_chat, adapter, model):
        mock_chat.return_value = _reply("{}")

        with pytest.raises(JSONPlanParseError):
            adapter.scope(model, "topic", _corpus())

        assert "<OUTPUT_LANGUAGE>" not in _messages(mock_chat)[0]["content"]


def _cut(content: str) -> dict:
    """A reply that stopped at max_tokens."""
    return {"choices": [{"message": {"content": content}, "finish_reason": "length"}]}


def _done(content: str) -> dict:
    return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}


_CHAT = "app.features.deep_research_report.data.report_llm_adapter.chat_completion"


class TestCutOffProse:
    """A section or summary never ships cut off: it is written again with twice the room, then trimmed."""

    @staticmethod
    def _write(adapter, model):
        return adapter.write_section(model, "topic", OutlineSection(key="s1", title="Prep", order_index=0),
                                     "[Doc 1] ...", [1], "")

    @patch(_CHAT)
    def test_a_cut_off_section_is_written_again_with_twice_the_room(self, mock_chat, adapter, model):
        from app.core.config import settings
        mock_chat.side_effect = [_cut("Prep starts on the daily chart [Doc 1]. Then the prof"),
                                 _done("Prep starts on the daily chart [Doc 1]. Then the profile [Doc 1].")]

        assert self._write(adapter, model) == "Prep starts on the daily chart [Doc 1]. Then the profile [Doc 1]."
        assert [c.kwargs["max_tokens"] for c in mock_chat.call_args_list] == [
            settings.REPORT_SECTION_MAX_TOKENS, 2 * settings.REPORT_SECTION_MAX_TOKENS]

    @patch(_CHAT)
    def test_cut_off_twice_keeps_only_complete_sentences(self, mock_chat, adapter, model):
        mock_chat.side_effect = [_cut("A [Doc 1]. B"), _cut("Prep starts on the daily chart [Doc 1]. Then the prof")]

        assert self._write(adapter, model) == "Prep starts on the daily chart [Doc 1]."

    @patch(_CHAT)
    def test_a_finished_section_costs_one_call(self, mock_chat, adapter, model):
        mock_chat.return_value = _done("Done [Doc 1].")

        assert self._write(adapter, model) == "Done [Doc 1]."
        assert mock_chat.call_count == 1

    @patch(_CHAT)
    def test_the_summary_is_held_to_the_same_rule(self, mock_chat, adapter, model):
        mock_chat.side_effect = [_cut("x"), _cut("The report finds two levels [Doc 2]. It also")]

        assert adapter.write_summary(model, "topic", "digest", [2]) == "The report finds two levels [Doc 2]."

    def test_the_section_budget_leaves_room_for_the_longer_retry(self, adapter, model, monkeypatch):
        from app.core.config import settings
        monkeypatch.setattr(settings, "REPORT_SECTION_EVIDENCE_TOKENS", 10**9)
        model.model_instance.n_ctx.return_value = 20_000
        section = OutlineSection(key="s1", title="T", order_index=0)

        budget = adapter.get_section_token_budget(model, section, "topic")

        fixed = 10   # the fixture's tokenizer counts every text as 10 tokens
        assert budget == 20_000 - fixed - 2 * settings.REPORT_SECTION_MAX_TOKENS - adapter.TEMPLATE_MARGIN_TOKENS


class TestCutOffScoping:
    _FULL = json.dumps({"title": "Levels", "sections": [{"key": "s1", "title": "Prep"}],
                        "sub_questions": [{"section_key": "s1", "text": "how is the day prepared"}]})

    @patch(_CHAT)
    def test_a_cut_off_plan_is_asked_again_with_twice_the_room(self, mock_chat, adapter, model):
        from app.core.config import settings
        mock_chat.side_effect = [_cut('{"title": "Levels", "sections": [{"key": "s1", "ti'), _done(self._FULL)]

        plan = adapter.scope(model, "topic", _corpus())

        assert [q.text for q in plan.sub_questions] == ["how is the day prepared"]
        assert [c.kwargs["max_tokens"] for c in mock_chat.call_args_list] == [
            settings.REPORT_PLAN_MAX_TOKENS, 2 * settings.REPORT_PLAN_MAX_TOKENS]

    @patch(_CHAT)
    def test_cut_off_twice_keeps_the_sections_and_questions_it_finished(self, mock_chat, adapter, model):
        partial = ('{"title": "Levels", "sections": [{"key": "s1", "title": "Prep"}, {"key": "s2", '
                   '"title": "Positioning"}], "sub_questions": [{"section_key": "s1", "text": "how is the '
                   'day prepared"}, {"section_key": "s2", "text": "who is trap')
        mock_chat.side_effect = [_cut(partial[:40]), _cut(partial)]

        plan = adapter.scope(model, "topic", _corpus())

        assert [s.title for s in plan.sections] == ["Prep", "Positioning"]
        assert [q.text for q in plan.sub_questions] == ["how is the day prepared"]

    @patch(_CHAT)
    def test_nothing_finished_still_fails_closed(self, mock_chat, adapter, model):
        mock_chat.side_effect = [_cut('{"title": "Lev'), _cut('{"title": "Levels", "sections": [{"key": "s1", "ti')]

        with pytest.raises(JSONPlanParseError, match="cut off"):
            adapter.scope(model, "topic", _corpus())

    @patch(_CHAT)
    def test_a_large_library_is_listed_only_up_to_the_cap(self, mock_chat, adapter, model, monkeypatch):
        from app.core.config import settings
        monkeypatch.setattr(settings, "REPORT_SCOPE_MAX_LISTED_SOURCES", 3)
        corpus = CorpusDigest(indexed_source_count=10, indexed_chunk_count=100, sources=[
            IndexedSource(source_id=uuid.uuid4(), name=f"Lecture {n}", chunk_count=10) for n in range(10)])
        mock_chat.return_value = _done(self._FULL)

        adapter.scope(model, "topic", corpus)

        user = _messages(mock_chat)[1]["content"]
        assert "Lecture 2" in user and "Lecture 3" not in user
        assert "and 7 more source(s)" in user
        assert "10 indexed recording(s)" in user


class TestOutlineIndexBudget:
    def test_the_index_gets_the_window_less_the_prompt_around_it_and_the_reply(self, adapter, model):
        from app.core.config import settings
        plan = ResearchPlan(report_id=uuid.uuid4(), topic="t",
                            sections=[OutlineSection(key="s1", title="A", order_index=0)])

        budget = adapter.get_outline_index_budget(model, plan)

        fixed = 2 * 10   # system + user message, 10 tokens each with the fixture's tokenizer
        assert budget == 131072 - fixed - settings.REPORT_OUTLINE_MAX_TOKENS - adapter.TEMPLATE_MARGIN_TOKENS


class TestAuditCitations:
    @patch(_CHAT)
    def test_verdicts_are_read_with_their_quotes_and_junk_is_ignored(self, mock_chat, adapter, model):
        mock_chat.return_value = _done(json.dumps({"verdicts": [
            {"id": 1, "claim": True, "support": [{"doc": 100, "quote": "a line in the sand"},
                                                  {"doc": "Doc 101", "quote": "carried forward"}]},
            {"id": 2, "claim": False, "support": []},
            {"id": 9, "claim": True, "support": []},          # no such sentence
            {"id": 1, "claim": False},                        # a second verdict for S1
            "junk",
        ]}))

        verdicts = adapter.audit_citations(model, "S1: a\nS2: b", 2, "[Doc 100] ...")

        assert verdicts[1].claim and verdicts[1].supported_by == (100, 101)
        assert verdicts[1].quotes == ("a line in the sand", "carried forward")
        assert verdicts[2].claim is False
        assert set(verdicts) == {1, 2}

    @patch(_CHAT)
    def test_the_reply_is_sized_to_the_sentences_it_must_judge(self, mock_chat, adapter, model):
        from app.features.deep_research_report.data.report_llm_adapter import AUDIT_TOKENS_PER_SENTENCE
        mock_chat.return_value = _done('{"verdicts": []}')

        adapter.audit_citations(model, "S1: a", 10, "")

        assert mock_chat.call_args.kwargs["max_tokens"] == AUDIT_TOKENS_PER_SENTENCE * 10 + 200
        assert mock_chat.call_args.kwargs["temperature"] == 0.0
