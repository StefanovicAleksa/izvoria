# Path: app/features/deep_research_report/utils/evidence_bank.py

"""
The evidence memory bank: turning a sweep's raw hits into a stably numbered, deduplicated set of
`EvidenceEntry` rows, and slicing that set back out per section at writing time.

Numbering happens exactly once, over the whole bank, before any section is written. That is what makes a
`[Doc N]` mean the same thing in section 2, in section 7, in the summary, in the references table, in the
desktop's click-to-verify panel and in a resumed run three days later.
"""

import uuid
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from app.core.anchors.domain.enums import AnchorKind
from app.core.anchors.utils.formatting import format_location
from app.core.language.domain.entities import DocumentRules
from app.features.deep_research_report.domain.entities import EvidenceEntry, OutlineSection, ResearchPlan
from app.features.deep_research_report.domain.enums import EvidenceOrigin
from app.features.qa_generation.utils.context_packer import (
    chunk_source_text, header_tokens, order_for_reading,
)
from app.features.rag_retrieval.domain.entities import RetrievedChunk

# How much of a chunk's transcript the planner sees per bank entry. Long enough to judge relevance, short
# enough that a 200-entry bank still fits one prompt alongside the outline.
DIGEST_CHARS = 200

_UNKNOWN_SOURCE = "Unknown source"


def build_digest(chunk: RetrievedChunk) -> str:
    """
    The head of a chunk's VERBATIM transcript, for the planner's bank index.

    `raw_text`, never `text_payload`: the generated situating context inside `text_payload` is there to make
    retrieval work, and is explicitly not citable source material. A digest built from it would let the
    planner assign — and ultimately let the report cite — a sentence no human ever said.
    """
    text = " ".join(chunk_source_text(chunk).split())
    if len(text) <= DIGEST_CHARS:
        return text
    return text[:DIGEST_CHARS].rstrip() + "…"


def dedupe_hits(
        hits: Iterable[Tuple[RetrievedChunk, EvidenceOrigin, Optional[str]]]
) -> List[Tuple[RetrievedChunk, EvidenceOrigin, Optional[str]]]:
    """
    Collapses the fan-out's overlap. A chunk surfaced by three sub-questions is one piece of evidence, not
    three: it gets one doc number, and (if scrubbing is on) is judged once instead of three times.

    The best-scoring occurrence wins, so a chunk keeps the score of the query it matched best. `found_by`
    and `origin` come from that same occurrence, which is why a chunk that both a sub-question and the
    sweep found is attributed to whichever ranked it higher rather than to whichever ran first.

    "Higher" is only meaningful within one scale. A reranked occurrence therefore beats an unreranked one
    outright, whatever the numbers say -- see `_rank_key`.
    """
    best: Dict[uuid.UUID, Tuple[RetrievedChunk, EvidenceOrigin, Optional[str]]] = {}
    for chunk, origin, found_by in hits:
        existing = best.get(chunk.chunk_id)
        if existing is None or _rank_key(chunk) > _rank_key(existing[0]):
            best[chunk.chunk_id] = (chunk, origin, found_by)
    return list(best.values())


def _rank_key(chunk: RetrievedChunk) -> Tuple[int, float]:
    """
    Sorts reranked occurrences above unreranked ones first, and only then by score.

    The two scores are not comparable. A cross-encoder emits raw logits -- commonly negative for a weak
    pair, and `RAG_RERANK_MIN_SCORE` always keeps a query's top candidate however it scored -- while RRF
    yields small positives around 1/(k+rank). Comparing them directly let a sweep hit at 0.016 beat the
    reranked occurrence of the same chunk at -2.0, which silently cost that chunk its `rerank_score`,
    flipped its `origin` to SWEEP and dropped its `found_by`. That last one is not cosmetic: `found_by`
    is what credits a sub-question in `QueryAttempt.chunks_added`, so an exhaustive round would read
    "NOTHING NEW -- these words are not in this archive" about a query that had in fact found something,
    and re-word a query that was working.
    """
    if chunk.rerank_score is not None:
        return (1, chunk.rerank_score)
    return (0, chunk.relevance_score)


def assign_by_provenance(plan: ResearchPlan, evidence: List[EvidenceEntry]) -> List[OutlineSection]:
    """
    Each section's evidence = the excerpts its own sub-questions found, for when the outline pass gave no usable
    reply. Deterministic and grounded in the search itself: an excerpt goes to the section whose question
    surfaced it (`found_by`), so a section ends up empty -- "not covered" -- only when its own searches found
    nothing. Sweep and neighbour hits were found by no question and stay unassigned, as the outline pass is
    free to leave an excerpt unassigned too. Without this a single cut-off reply left every section empty and
    the report said the corpus had nothing, about material it had just gathered.
    """
    section_of = {question.text: question.section_key for question in plan.sub_questions}
    numbers: Dict[str, List[int]] = {section.key: [] for section in plan.sections}
    for entry in evidence:
        key = section_of.get(entry.found_by) if entry.found_by is not None else None
        if key in numbers:
            numbers[key].append(entry.doc_number)
    return [
        section.model_copy(update={"evidence_doc_numbers": sorted(numbers[section.key])})
        for section in plan.sections
    ]


# A section handed more than this share of a bank this big was not assigned anything: the outline model listed
# (nearly) every excerpt. Seen in practice: six sections each given 190 of 198 excerpts, so every section read the
# same first dozen and the report cited two recordings out of a bank drawn from twenty.
DEGENERATE_ASSIGNMENT_SHARE = 0.5
DEGENERATE_ASSIGNMENT_MIN_BANK = 20


def repair_degenerate_assignment(
        sections: List[OutlineSection],
        plan: ResearchPlan,
        evidence: List[EvidenceEntry],
) -> Tuple[List[OutlineSection], List[str]]:
    """
    Sections whose assignment is "everything" get their own search's hits instead (assign_by_provenance), and the
    keys repaired. A real assignment is selective; one that hands a section most of the bank carries no
    information, and writing from it means writing from whatever happens to come first.
    """
    if len(evidence) < DEGENERATE_ASSIGNMENT_MIN_BANK:
        return sections, []
    limit = DEGENERATE_ASSIGNMENT_SHARE * len(evidence)
    by_provenance = {s.key: s.evidence_doc_numbers for s in assign_by_provenance(plan, evidence)}
    repaired: List[str] = []
    out: List[OutlineSection] = []
    for section in sections:
        if len(set(section.evidence_doc_numbers)) > limit:
            repaired.append(section.key)
            section = section.model_copy(update={"evidence_doc_numbers": by_provenance.get(section.key, [])})
        out.append(section)
    return out, repaired


def rank_for_section(
        pairs: List[Tuple[int, RetrievedChunk]],
        entries_by_number: Dict[int, EvidenceEntry],
        own_queries: Iterable[str],
) -> List[Tuple[int, RetrievedChunk]]:
    """
    A section's evidence, most relevant to it first: what its own questions found, then what other questions
    found, then neighbours, then sweep hits; best rerank score first within each. Packing takes from the front,
    so when a section has more evidence than its budget it keeps the excerpts about it, not the lowest-numbered.
    """
    own = set(own_queries)

    def priority(pair: Tuple[int, RetrievedChunk]) -> Tuple[int, float, int]:
        number, _ = pair
        entry = entries_by_number[number]
        if entry.found_by is not None and entry.found_by in own:
            rank = 0
        else:
            rank = {EvidenceOrigin.FAN_OUT: 1, EvidenceOrigin.NEIGHBOR: 2, EvidenceOrigin.SWEEP: 3}.get(entry.origin, 4)
        score = entry.rerank_score if entry.rerank_score is not None else float("-inf")
        return rank, -score, number

    return sorted(pairs, key=priority)


def number_bank(
        hits: List[Tuple[RetrievedChunk, EvidenceOrigin, Optional[str]]],
        source_names: Dict[uuid.UUID, str],
        scrubbed_ids: Optional[Iterable[uuid.UUID]] = None,
) -> List[EvidenceEntry]:
    """
    Assigns `[Doc 1..N]` across the whole bank in reading order and returns the numbered entries.

    Reading order (grouped by source, chronological within a source) rather than rank order, for the same
    reason the chat path uses it: a reader following citations through the references table should move
    through each recording as a timeline, not bounce around by relevance score.
    """
    scrubbed = set(scrubbed_ids or ())
    by_id = {chunk.chunk_id: (chunk, origin, found_by) for chunk, origin, found_by in hits}

    ordered_chunks = order_for_reading([chunk for chunk, _, _ in hits])

    entries: List[EvidenceEntry] = []
    for number, chunk in enumerate(ordered_chunks, start=1):
        _, origin, found_by = by_id[chunk.chunk_id]
        entries.append(EvidenceEntry(
            doc_number=number,
            chunk_id=chunk.chunk_id,
            source_id=chunk.source_id,
            source_name=source_names.get(chunk.source_id, _UNKNOWN_SOURCE),
            start_sec=chunk.start_sec,
            end_sec=chunk.end_sec,
            anchor_kind=chunk.anchor_kind,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            section_path=chunk.section_path,
            speaker_labels=list(chunk.speaker_labels),
            digest=build_digest(chunk),
            origin=origin,
            found_by=found_by,
            rerank_score=chunk.rerank_score,
            scrubbed=chunk.chunk_id in scrubbed,
        ))
    return entries


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def build_bank_index(entries: List[EvidenceEntry]) -> str:
    """
    The whole bank as one line per entry, for the outline-optimisation call.

    This is the trick that keeps planning and writing inside a single model acquisition: the planner never
    reads full transcripts, only this index, so even a 200-entry bank costs ~12K tokens and leaves the
    128K window free for the section writes that follow on the same loaded model.
    """
    return "\n".join(bank_index_line(entry) for entry in entries)


def bank_index_line(entry: EvidenceEntry) -> str:
    location = entry_location(entry)
    if entry.anchor_kind is AnchorKind.TIME:
        speakers = ", ".join(entry.speaker_labels) if entry.speaker_labels else "unlabelled"
        location = f"{location}, {speakers}"
    return f"[Doc {entry.doc_number}] {entry.source_name} ({location}): {entry.digest}"


def _index_priority(entry: EvidenceEntry) -> Tuple[int, float]:
    """What the planner sees first when not everything fits: what a question found, best rerank first; then
    neighbours of those; then sweep hits, which no question asked for."""
    rank = {EvidenceOrigin.FAN_OUT: 0, EvidenceOrigin.NEIGHBOR: 1, EvidenceOrigin.SWEEP: 2}.get(entry.origin, 3)
    score = entry.rerank_score if entry.rerank_score is not None else float("-inf")
    return rank, -score


def fit_bank_index(
        entries: List[EvidenceEntry],
        budget_tokens: int,
        count_tokens: Callable[[str], int],
) -> Tuple[str, int]:
    """
    The bank index cut to `budget_tokens`, and how many entries it left out.

    The settings keep a bank well inside the window (see worst_case_bank_size), so this is the guard for a
    setting raised later, not the normal path. Left-out entries stay in the bank; the planner just cannot
    assign them, exactly as it may leave any entry unassigned. Kept entries stay in reading order.
    """
    lines = {entry.doc_number: bank_index_line(entry) for entry in entries}
    costs = {number: count_tokens(line) + 1 for number, line in lines.items()}   # +1: the newline
    if sum(costs.values()) <= budget_tokens:
        return "\n".join(lines[entry.doc_number] for entry in entries), 0

    kept, spent = set(), 0
    for entry in sorted(entries, key=_index_priority):
        cost = costs[entry.doc_number]
        if spent + cost <= budget_tokens:
            kept.add(entry.doc_number)
            spent += cost
    shown = [lines[entry.doc_number] for entry in entries if entry.doc_number in kept]
    return "\n".join(shown), len(entries) - len(kept)


def worst_case_bank_size(settings) -> int:
    """
    The most entries a report's evidence bank can hold under `settings`: what every prompt that reads the bank
    has to fit. Round 1 runs every sub-question plus the per-source sweep; each further round of an exhaustive
    run runs at most REPORT_FOLLOWUP_QUERIES_PER_ROUND follow-ups; every bank build adds neighbours (one each
    side) around the top RAG_NEIGHBOR_EXPANSION_TOP_K hits.
    """
    neighbours = 2 * settings.RAG_NEIGHBOR_EXPANSION_TOP_K
    first = (settings.REPORT_MAX_SUB_QUESTIONS * settings.REPORT_RERANK_TOP_N
             + settings.REPORT_SWEEP_MAX_SOURCES * settings.REPORT_SWEEP_PER_SOURCE + neighbours)
    later = settings.REPORT_FOLLOWUP_QUERIES_PER_ROUND * settings.REPORT_RERANK_TOP_N + neighbours
    return first + (settings.REPORT_MAX_GATHER_ROUNDS - 1) * later


def entry_location(entry: EvidenceEntry, rules: Optional[DocumentRules] = None) -> str:
    """
    Where a bank entry sits in its source: "00:12:31–00:14:02", or "p. 7 · Article 7 Termination". `rules` label
    it in a given language (the report's); the active language's otherwise.
    """
    return format_location(entry.anchor_kind, entry.start_sec, entry.end_sec,
                           entry.page_start, entry.page_end, entry.section_path, rules)


def build_section_digest(sections: Iterable[Tuple[str, str]], max_chars: int = 600) -> str:
    """
    Written sections as (title, body) pairs, trimmed, for the executive summary call.

    The summary is composed from section prose rather than from evidence on purpose: it is the one part of
    a report that synthesises across sections, so it is the easiest place to invent a connection no source
    supports. Giving it the sections' own words -- already cited and already validated -- means the worst
    it can do is restate them.
    """
    parts = []
    for title, body in sections:
        text = " ".join(body.split())
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "…"
        parts.append(f"## {title}\n{text}")
    return "\n\n".join(parts)


def chunks_for_section(
        doc_numbers: Iterable[int],
        entries_by_number: Dict[int, EvidenceEntry],
        chunk_lookup: Dict[uuid.UUID, RetrievedChunk],
) -> List[Tuple[int, RetrievedChunk]]:
    """
    This section's slice of the bank, as (doc_number, chunk) pairs in ascending doc order.

    Numbers whose chunk is missing -- deleted by a re-ingest between gathering and writing -- are dropped
    rather than rendered as an empty document, so the writer is never shown a `[Doc N]` header with no
    text under it and invited to cite it anyway.
    """
    pairs: List[Tuple[int, RetrievedChunk]] = []
    for number in sorted(set(doc_numbers)):
        entry = entries_by_number.get(number)
        if entry is None:
            continue
        chunk = chunk_lookup.get(entry.chunk_id)
        if chunk is None:
            continue
        pairs.append((number, chunk))
    return pairs


def pack_section_evidence(
        pairs: List[Tuple[int, RetrievedChunk]],
        token_budget: int,
        count_tokens: Callable[[str], int],
) -> List[Tuple[int, RetrievedChunk]]:
    """
    Trims a section's evidence to its token budget, keeping the best-numbered-first order stable.

    Mirrors `select_within_budget`: a chunk that doesn't fit is skipped rather than ending the selection,
    so a shorter one further down can still use the remaining room. Kept separate because the report packs
    (number, chunk) pairs whose numbers are already fixed bank-wide, while the chat path numbers as it packs.
    """
    selected: List[Tuple[int, RetrievedChunk]] = []
    used = 0
    for number, chunk in pairs:
        cost = count_tokens(chunk_source_text(chunk)) + header_tokens(chunk)
        if used + cost > token_budget:
            continue
        selected.append((number, chunk))
        used += cost
    return selected
