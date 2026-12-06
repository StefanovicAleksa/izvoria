# Path: app/features/deep_research_report/utils/truncation.py

"""
What to do with a model reply that hit its max_tokens cap.

Both helpers are pure, so the rules are tested as text, not as model behaviour:

- `trim_to_last_sentence` keeps prose up to its last complete sentence, with the [Doc N] tags that close it. A
  report must never ship half a claim: the sentence a cut-off ends in has usually not reached its citation yet.
- `salvage_truncated_json` recovers the complete part of a cut-off JSON object (every array element and field that
  was closed before the cut), for the calls where a partial answer beats none.
"""

import json
import re
from typing import List, Optional, Tuple

# A sentence end: terminal punctuation, any closing quotes or brackets, then the citations that belong to it --
# both "claim [Doc 3]." and "claim. [Doc 3]" -- followed by whitespace or the end of the text.
_SENTENCE_END = re.compile(r"[.!?…][\"'”’)\]]*(?:[ \t]*\[Doc \d+])*(?=\s|$)")

# How many cut points salvage tries before giving up; a reply has far fewer closed values than this near its end
_MAX_SALVAGE_ATTEMPTS = 200


def trim_to_last_sentence(text: str) -> str:
    """The text up to the end of its last complete sentence ("" if it has none)."""
    last_end = None
    for match in _SENTENCE_END.finditer(text):
        last_end = match.end()
    return text[:last_end].rstrip() if last_end is not None else ""


def salvage_truncated_json(raw: str) -> Optional[dict]:
    """
    The largest prefix of a cut-off JSON object that parses once its open brackets are closed, or None.

    Cut points are taken only right after a value closed (a `}` or `]` outside a string), so no string or number is
    ever completed by guesswork: what comes back is exactly what the model finished writing.
    """
    start = raw.find("{")
    if start < 0:
        return None

    stack: List[str] = []
    cuts: List[Tuple[int, Tuple[str, ...]]] = []
    in_string = escaped = False
    for index in range(start, len(raw)):
        char = raw[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append(char)
        elif char in "}]":
            if not stack:
                break
            stack.pop()
            if not stack:
                return _loads_dict(raw[start:index + 1])   # complete after all; nothing to salvage
            cuts.append((index + 1, tuple(stack)))

    for cut, open_brackets in reversed(cuts[-_MAX_SALVAGE_ATTEMPTS:]):
        prefix = raw[start:cut].rstrip().rstrip(",")
        closers = "".join("}" if bracket == "{" else "]" for bracket in reversed(open_brackets))
        parsed = _loads_dict(prefix + closers)
        if parsed is not None:
            return parsed
    return None


def _loads_dict(candidate: str) -> Optional[dict]:
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None
