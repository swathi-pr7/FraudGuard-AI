"""Text side of inference (pure Python): sentence splitting and over-long segment chunking.

The source is normalised first (``itm_common.normalise``, as the eval does: NFC, ASCII digits, '|' -> danda, ...),
then split into sentences, so splitting sees the danda / double danda as sentence ends.
"""
from __future__ import annotations

import re

DANDA, DOUBLE_DANDA = chr(0x0964), chr(0x0965)
_CLOSERS = "\"')]}" + chr(0x201D) + chr(0x2019)
# a run of terminal marks, optional closing quotes/brackets, then whitespace = a sentence boundary candidate
_BOUNDARY = re.compile("([.?!" + DANDA + DOUBLE_DANDA + "]+[" + re.escape(_CLOSERS) + r"]*)\s+")
# English abbreviations that end in '.' but rarely end a sentence (lower-cased, without the final '.')
ABBREVIATIONS = frozenset({"mr", "mrs", "ms", "dr", "prof", "st", "sr", "jr", "vs", "etc", "e.g", "i.e", "no",
                           "inc", "ltd", "co", "corp", "fig", "approx", "dept", "est", "govt", "mt", "rs", "u.s",
                           "a.m", "p.m", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
                           "nov", "dec"})
# Indic abbreviations written with '.', built from code points (no typed escapes)
_c = lambda *cps: "".join(map(chr, cps))  # noqa: E731
INDIC_ABBREVIATIONS = frozenset({
    _c(0x0921, 0x0949),                                   # hi/mr Dr.
    _c(0x0936, 0x094D, 0x0930, 0x0940),                   # hi/mr Shri.
    _c(0x0938, 0x0941, 0x0936, 0x094D, 0x0930, 0x0940),   # hi/mr Sushri.
})


def _protected(text: str, mark_start: int, after: int) -> bool:
    """True if a '.' boundary at ``mark_start`` should not split: an abbreviation, a single-letter initial,
    or a lower-case Latin word right after (``approx. five``)."""
    if text[mark_start] != "." or text[mark_start:after].strip(_CLOSERS + " \t\n").strip(".") != "":
        return False
    word = re.search(r"(\S+)$", text[:mark_start])
    w = word.group(1).lower().lstrip("(\"'") if word else ""
    if w in ABBREVIATIONS or (len(w) == 1 and w.isalpha()):
        return True
    if w in INDIC_ABBREVIATIONS or (w and len(w) <= 2 and not w.isascii() and w[0].isalpha()):
        return True  # Indic honorific / initial (डॉ.), short non-Latin word before '.'
    return after < len(text) and "a" <= text[after] <= "z"


def split_sentences(text: str) -> list[str]:
    """Split one normalised line into sentences at '.', '?', '!', danda, double danda followed by whitespace.
    Decimal numbers (``3.5``) never split (no whitespace); English abbreviations and initials are kept."""
    out, start = [], 0
    for m in _BOUNDARY.finditer(text):
        if _protected(text, m.start(1), m.end()):
            continue
        piece = text[start:m.end(1)].strip()
        if piece:
            out.append(piece)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def chunk_ids(text: str, encode, budget: int) -> list[list[int]]:
    """Token ids of ``text`` in pieces of at most ``budget`` tokens: whole text if it fits, else greedy runs of
    whole words (each run re-encoded), and a word longer than the budget alone is cut by tokens."""
    ids = encode(text)
    if len(ids) <= budget:
        return [ids]
    out: list[list[int]] = []
    cur: list[str] = []
    cur_ids: list[int] = []
    for w in text.split():
        trial = encode(" ".join(cur + [w]))
        if len(trial) <= budget:
            cur, cur_ids = cur + [w], trial
            continue
        if cur:
            out.append(cur_ids)
        wid = encode(w)
        if len(wid) <= budget:
            cur, cur_ids = [w], wid
        else:
            out += [wid[i:i + budget] for i in range(0, len(wid), budget)]
            cur, cur_ids = [], []
    if cur:
        out.append(cur_ids)
    return out
