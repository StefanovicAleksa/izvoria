# Path: app/features/deep_research_report/utils/citation_audit.py

"""
The deterministic half of the citation audit: cutting written prose into sentences, and applying the model's
verdict on each one. Pure, so the rules are tested as text.

Why an audit at all: normalize_citation_tags only proves a [Doc N] is one the writer was allowed to cite, not that
document N says what the sentence claims. A report once credited the "line in the sand" to the VWAP unit, which
never mentions it, three times in its executive summary. The product's promise is that every claim is traceable
to a source that states it; an allowed-but-wrong citation breaks that promise while looking like it keeps it.

The verdict per sentence (CitationVerdict):
- not a claim (an introduction, a transition, "the excerpts do not cover X"): kept exactly as written;
- a claim some shown excerpt supports: kept, its citations replaced by the ones that support it;
- a claim nothing shown supports: removed.
A sentence the audit returned no verdict for is kept as written: the audit can only remove what it judged.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Dict, Iterable, List, Optional, Tuple

from app.features.deep_research_report.domain.entities import CitationVerdict

_DOC_TAG = re.compile(r"\s*\[Doc (\d+)]")
# A sentence end, with the closing quotes/brackets and the citations that belong to it (as in utils/truncation)
_SENTENCE_END = re.compile(r"[.!?…][\"'”’)\]]*(?:[ \t]*\[Doc \d+])*(?=\s|$)")
# Lines that are structure, not claims: headings, bold-only sub-headings, table rows, rules
_STRUCTURE_LINE = re.compile(r"^\s*(#{1,6}\s|\*\*[^*]+\*\*:?\s*$|\|.*\|\s*$|-{3,}\s*$|\*{3,}\s*$)")
_LIST_MARKER = re.compile(r"^(\s*(?:[*+-]|\d+[.)])\s+)")
# Trailing punctuation a re-attached citation goes before: "claim [Doc 3]." not "claim. [Doc 3]"
_TRAILING_PUNCT = re.compile(r"([.!?…][\"'”’)\]]*)$")

# A sentence keeps at most this many citations: a vague sentence "supported" by a dozen excerpts is supported by none
MAX_CITATIONS_PER_SENTENCE = 3
# A quote must be this long to vouch for anything, and match the excerpt this closely (transcripts carry speaker
# tags and fillers the model may smooth over when copying)
MIN_QUOTE_WORDS = 5
QUOTE_MATCH_RATIO = 0.85
_WORD = re.compile(r"\w+", re.UNICODE)
_SPEAKER_TAG = re.compile(r"\[[^\]]*@\s*[\d:]+\]:?")


@dataclass
class AuditOutcome:
    text: str
    removed: List[str] = field(default_factory=list)
    recited: int = 0


@dataclass
class _Segment:
    text: str
    sentence: bool


def split_for_audit(markdown: str) -> List[_Segment]:
    """Sentences and the structure around them; joining every segment's text gives the input back exactly."""
    segments: List[_Segment] = []
    for line in markdown.split("\n"):
        if segments:
            segments.append(_Segment("\n", False))
        if not line.strip() or _STRUCTURE_LINE.match(line):
            segments.append(_Segment(line, False))
            continue
        marker = _LIST_MARKER.match(line)
        if marker:
            segments.append(_Segment(marker.group(1), False))
            line = line[marker.end():]
        start = 0
        for match in _SENTENCE_END.finditer(line):
            _add_sentence(segments, line[start:match.end()])
            start = match.end()
        _add_sentence(segments, line[start:])
    return segments


def _add_sentence(segments: List[_Segment], piece: str) -> None:
    if not piece:
        return
    lead = piece[:len(piece) - len(piece.lstrip())]
    if lead:
        segments.append(_Segment(lead, False))
    body = piece.strip() if piece.strip() else ""
    if body:
        segments.append(_Segment(body, True))
    trail = piece[len(lead) + len(body):] if body else ""
    if trail:
        segments.append(_Segment(trail, False))


def numbered_sentences(segments: List[_Segment]) -> str:
    """The sentences as the audit prompt shows them: "S1: ...", one per line."""
    return "\n".join(f"S{i}: {s.text}" for i, s in enumerate(_sentences(segments), start=1))


def sentence_count(segments: List[_Segment]) -> int:
    return len(_sentences(segments))


def verify_quotes(verdicts: Dict[int, CitationVerdict], excerpts: Dict[int, str]) -> Dict[int, CitationVerdict]:
    """
    Keeps, for each claim, only the documents whose quote really is in that document's text, at most
    MAX_CITATIONS_PER_SENTENCE. The model judges; this checks its judgement against the source, so a citation it
    misattributed, or a quote it made up, cannot survive however confident the verdict was.
    """
    normalised = {number: _words(_SPEAKER_TAG.sub(" ", text)) for number, text in excerpts.items()}
    checked: Dict[int, CitationVerdict] = {}
    for number, verdict in verdicts.items():
        if not verdict.claim:
            checked[number] = verdict
            continue
        docs: List[int] = []
        for doc, quote in zip(verdict.supported_by, verdict.quotes):
            if doc in docs or doc not in normalised:
                continue
            if _quote_in(_words(quote), normalised[doc]):
                docs.append(doc)
            if len(docs) == MAX_CITATIONS_PER_SENTENCE:
                break
        checked[number] = CitationVerdict(claim=True, supported_by=tuple(docs))
    return checked


def _words(text: str) -> List[str]:
    folded = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return _WORD.findall(folded)


def _quote_in(quote: List[str], source: List[str]) -> bool:
    if len(quote) < MIN_QUOTE_WORDS or not source:
        return False
    joined_quote, joined_source = " ".join(quote), " ".join(source)
    if joined_quote in joined_source:
        return True
    # Close enough: the longest run of words in common covers most of the quote
    matcher = SequenceMatcher(None, source, quote, autojunk=False)
    blocks = matcher.get_matching_blocks()
    window = max((b.size for b in blocks), default=0)
    if window / len(quote) >= QUOTE_MATCH_RATIO:
        return True
    # Or the quote's words appear in order within a span barely longer than the quote (fillers dropped)
    best = max((b for b in blocks if b.size), key=lambda b: b.size, default=None)
    if best is None:
        return False
    start = max(0, best.a - best.b - 3)
    span = source[start:start + int(len(quote) * 1.5) + 6]
    ratio = SequenceMatcher(None, span, quote, autojunk=False)
    matched = sum(b.size for b in ratio.get_matching_blocks())
    return matched / len(quote) >= QUOTE_MATCH_RATIO


def apply_verdicts(segments: List[_Segment], verdicts: Dict[int, CitationVerdict],
                   allowed: Iterable[int]) -> AuditOutcome:
    """Applies one verdict per sentence (keyed 1..N, in reading order) and reassembles the prose."""
    allowed_set = set(allowed)
    outcome = AuditOutcome(text="")
    number = 0
    kept: List[Optional[str]] = []
    drop_next_space = False
    for segment in segments:
        if not segment.sentence:
            if drop_next_space and segment.text.strip() == "" and segment.text != "\n":
                kept.append(None)   # the gap after a removed sentence that opened its line
            else:
                kept.append(segment.text)
            drop_next_space = False
            continue
        number += 1
        verdict = verdicts.get(number)
        if verdict is None or not verdict.claim:
            kept.append(segment.text)
            continue
        docs = [n for n in dict.fromkeys(verdict.supported_by) if n in allowed_set]
        if not docs:
            outcome.removed.append(segment.text)
            # Take the gap before it with it; if it opened its line, the gap after it instead
            if kept and kept[-1] is not None and kept[-1].strip() == "" and kept[-1] != "\n" \
                    and not _LIST_MARKER.fullmatch(kept[-1] or ""):
                kept[-1] = None
            else:
                drop_next_space = True
            kept.append(None)
            continue
        rewritten = _with_citations(segment.text, docs)
        if rewritten != segment.text:
            outcome.recited += 1
        kept.append(rewritten)
    outcome.text = _reassemble(segments, kept)
    return outcome


def _with_citations(sentence: str, docs: List[int]) -> str:
    bare = _DOC_TAG.sub("", sentence).rstrip()
    tags = "".join(f"[Doc {n}]" for n in docs)
    punct = _TRAILING_PUNCT.search(bare)
    if punct:
        return f"{bare[:punct.start()].rstrip()} {tags}{punct.group(1)}"
    return f"{bare} {tags}"


def _reassemble(segments: List[_Segment], kept: List[Optional[str]]) -> str:
    """Joins what survived. A line that lost every sentence goes, list marker and all; blank runs collapse."""
    lines: List[List[Tuple[_Segment, Optional[str]]]] = [[]]
    for segment, text in zip(segments, kept):
        if segment.text == "\n" and not segment.sentence:
            lines.append([])
        else:
            lines[-1].append((segment, text))

    out: List[str] = []
    for line in lines:
        had_sentence = any(seg.sentence for seg, _ in line)
        if had_sentence and all(text is None for seg, text in line if seg.sentence):
            continue   # every claim on it was removed
        text = "".join(t for seg, t in line if t is not None)
        out.append(text.rstrip() if had_sentence else text)

    joined = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _sentences(segments: List[_Segment]) -> List[_Segment]:
    return [s for s in segments if s.sentence]
