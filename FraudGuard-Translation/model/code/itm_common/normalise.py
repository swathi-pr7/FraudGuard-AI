"""The one shared text normaliser (training, tokenizer, eval keys, eval references).

``normalise(text, lang)`` is pure, deterministic and idempotent. In order:
 1. Unicode NFC. NFC already gives one canonical form for nukta letters: the composition
    exclusions (e.g. Devanagari U+0958-095F, Bengali U+09DC/DD/DF, Odia U+0B5C/5D) stay
    decomposed (base + nukta), the same as IndicNLP's decomposition.
 2. Joiners. Old-style joiner sequences are first turned into their atomic letters
    (Malayalam chillus: consonant + virama + ZWJ; Bengali khanda ta: TA + virama + ZWJ).
    Then ZWNJ is removed everywhere and ZWJ is removed unless it sits between two emoji.
 3. One character map: BOM / soft hyphen / ZWSP / word joiner / bidi marks / other format and
    control characters are deleted; every Unicode space becomes ' '; line breaks become ' '
    (or '\\n' with ``keep_newlines``); curly / angle quotes become ASCII quotes; all dashes and
    the minus sign become '-'; '...' replaces the ellipsis; full-width ASCII forms become ASCII;
    native Indic digits become ASCII (``ascii_digits=True``, the default; see ``digits.py``);
    Odia VA (U+0B35) becomes BA (U+0B2C), as IndicNLP does.
 4. Script canonicalisation (looped to a fixed point): the Unicode Standard ch. 12
    "do not use" sequences (independent vowel + vowel sign) become the single letter
    (curated subset for Deva, Beng, Guru, Gujr, Orya, Telu, Mlym), and Odia YA + nukta
    becomes YYA (U+0B5F).
 5. Danda: '|' after a Devanagari / Bengali / Gurmukhi / Odia letter becomes DANDA, '||'
    becomes DOUBLE DANDA, and the spaces before a danda are removed.
 6. Whitespace runs collapse to one space; the text is stripped.

Not done (by design): NFKC (it folds superscripts and fractions), Devanagari unification,
Assamese RA/WA remapping, Marathi chandra-a folding, lower-casing.
"""

from __future__ import annotations

import re
import unicodedata

from .digits import TO_ASCII

NORMALISER_VERSION = "norm-v1"

ZWNJ = chr(0x200C)
ZWJ = chr(0x200D)


def _s(*cps: int) -> str:
    return "".join(chr(c) for c in cps)


# --- 2. joiner sequences -> atomic letters --------------------------------------------------
_ML_VIRAMA = 0x0D4D
_ML_CHILLU = {  # consonant -> atomic chillu
    0x0D23: 0x0D7A, 0x0D28: 0x0D7B, 0x0D30: 0x0D7C, 0x0D32: 0x0D7D, 0x0D33: 0x0D7E,
    0x0D15: 0x0D7F, 0x0D2E: 0x0D54, 0x0D2F: 0x0D55, 0x0D34: 0x0D56,
}
JOINER_SEQS: dict[str, str] = {_s(c, _ML_VIRAMA, 0x200D): chr(v) for c, v in _ML_CHILLU.items()}
JOINER_SEQS[_s(0x09A4, 0x09CD, 0x200D)] = chr(0x09CE)  # Bengali khanda ta

_EMOJI_RANGES = ((0x1F000, 0x1FAFF), (0x2600, 0x27BF), (0x2B00, 0x2BFF), (0xFE0F, 0xFE0F))
_EMOJI_CLASS = "[" + "".join(f"{chr(a)}-{chr(b)}" for a, b in _EMOJI_RANGES) + "]"
_ZW_RE = re.compile(f"{ZWNJ}|(?<!{_EMOJI_CLASS}){ZWJ}|{ZWJ}(?!{_EMOJI_CLASS})")

# --- 3. character map ------------------------------------------------------------------------
_DELETE = [0x00AD, 0x034F, 0x061C, 0x180E, 0x200B, 0x200E, 0x200F, 0x2060, 0x2061, 0x2062,
           0x2063, 0x2064, 0xFEFF, 0xFFF9, 0xFFFA, 0xFFFB]
_DELETE += list(range(0x202A, 0x202F)) + list(range(0x2066, 0x206A))
_DELETE += [c for c in range(0x20) if c not in (0x09, 0x0A, 0x0B, 0x0C, 0x0D)]
_DELETE += [0x7F] + [c for c in range(0x80, 0xA0) if c != 0x85]
_SPACES = [0x09, 0x0B, 0x0C, 0x00A0, 0x1680, 0x202F, 0x205F, 0x3000] + list(range(0x2000, 0x200B))
_NEWLINES = [0x0A, 0x0D, 0x85, 0x2028, 0x2029]
_SQUOTES = [0x2018, 0x2019, 0x201A, 0x201B, 0x00B4, 0xFF07]
_DQUOTES = [0x201C, 0x201D, 0x201E, 0x201F, 0x00AB, 0x00BB, 0xFF02]
_DASHES = [0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D]


def _build_table(keep_newlines: bool, ascii_digits: bool) -> dict[int, str | None]:
    t: dict[int, str | None] = {}
    for c in range(0xFF01, 0xFF5F):  # full-width ASCII forms
        t[c] = chr(c - 0xFEE0)
    for c in _DELETE:
        t[c] = None
    for c in _SPACES:
        t[c] = " "
    for c in _NEWLINES:
        t[c] = "\n" if keep_newlines else " "
    for c in _SQUOTES:
        t[c] = "'"
    for c in _DQUOTES:
        t[c] = '"'
    for c in _DASHES:
        t[c] = "-"
    t[0x2026] = "..."
    t[0x0B35] = chr(0x0B2C)  # Odia VA -> BA (IndicNLP)
    if ascii_digits:
        for k, v in TO_ASCII.items():
            t[k] = chr(v)
    return t


_TABLES = {(kn, ad): _build_table(kn, ad) for kn in (False, True) for ad in (False, True)}

# --- 4. script canonicalisation ------------------------------------------------------------
_DO_NOT_USE: list[tuple[tuple[int, int], int]] = [
    # Devanagari
    ((0x0905, 0x093E), 0x0906), ((0x0905, 0x0949), 0x0911), ((0x0906, 0x0945), 0x0911),
    ((0x0905, 0x094A), 0x0912), ((0x0906, 0x0946), 0x0912), ((0x0905, 0x094B), 0x0913),
    ((0x0906, 0x0947), 0x0913), ((0x0905, 0x094C), 0x0914), ((0x0906, 0x0948), 0x0914),
    ((0x090F, 0x0945), 0x090D), ((0x090F, 0x0946), 0x090E), ((0x090F, 0x0947), 0x0910),
    ((0x0905, 0x0945), 0x0972),
    # Bengali
    ((0x0985, 0x09BE), 0x0986), ((0x098B, 0x09C3), 0x09E0), ((0x098C, 0x09E2), 0x09E1),
    # Gurmukhi
    ((0x0A05, 0x0A3E), 0x0A06), ((0x0A72, 0x0A3F), 0x0A07), ((0x0A72, 0x0A40), 0x0A08),
    ((0x0A73, 0x0A41), 0x0A09), ((0x0A73, 0x0A42), 0x0A0A), ((0x0A72, 0x0A47), 0x0A0F),
    ((0x0A05, 0x0A48), 0x0A10), ((0x0A73, 0x0A4B), 0x0A13), ((0x0A05, 0x0A4C), 0x0A14),
    # Gujarati
    ((0x0A85, 0x0ABE), 0x0A86), ((0x0A85, 0x0AC5), 0x0A8D), ((0x0A85, 0x0AC7), 0x0A8F),
    ((0x0A85, 0x0AC8), 0x0A90), ((0x0A85, 0x0AC9), 0x0A91), ((0x0A85, 0x0ACB), 0x0A93),
    ((0x0A85, 0x0ACC), 0x0A94),
    # Odia
    ((0x0B05, 0x0B3E), 0x0B06), ((0x0B0F, 0x0B57), 0x0B10), ((0x0B13, 0x0B57), 0x0B14),
    ((0x0B2F, 0x0B3C), 0x0B5F),  # YA + nukta -> YYA (IndicTransToolkit fix)
    # Telugu
    ((0x0C12, 0x0C55), 0x0C13), ((0x0C12, 0x0C4C), 0x0C14),
    # Malayalam
    ((0x0D07, 0x0D57), 0x0D08), ((0x0D09, 0x0D57), 0x0D0A), ((0x0D0E, 0x0D46), 0x0D10),
    ((0x0D12, 0x0D3E), 0x0D13), ((0x0D12, 0x0D57), 0x0D14),
]
SEQ_MAP: dict[str, str] = {_s(*k): chr(v) for k, v in _DO_NOT_USE}
_SEQ_RE = re.compile("|".join(re.escape(k) for k in sorted(SEQ_MAP, key=lambda k: (-len(k), k))))
_SEQ_FIRST = frozenset(k[0] for k in SEQ_MAP)

# --- 5. danda -------------------------------------------------------------------------------
DANDA = chr(0x0964)
DOUBLE_DANDA = chr(0x0965)
_DANDA_LETTERS = "[" + "".join(
    f"{chr(a)}-{chr(b)}" for a, b in ((0x0900, 0x0963), (0x0970, 0x097F), (0x0980, 0x09E5),
                                       (0x09F0, 0x09FF), (0x0A00, 0x0A65), (0x0A70, 0x0A7F),
                                       (0x0B00, 0x0B65), (0x0B70, 0x0B7F))) + "]"
_DDANDA_RE = re.compile(f"({_DANDA_LETTERS}) *\\|\\|")
_DANDA_RE = re.compile(f"({_DANDA_LETTERS}) *\\|")
_SPACE_BEFORE_DANDA_RE = re.compile(f" +(?=[{DANDA}{DOUBLE_DANDA}])")

_SPACES_RE = re.compile(" {2,}")
_NL_RE = re.compile(" *\n[ \n]*")


def normalise(text: str, lang: str = "en", *, keep_newlines: bool = False,
              ascii_digits: bool = True) -> str:
    """Normalise one text. ``lang`` is accepted for API stability; the rules are script-based."""
    if not isinstance(text, str):
        raise TypeError("normalise() needs str")
    table = _TABLES[(keep_newlines, ascii_digits)]
    if text.isascii():
        t = text.translate(table)
    else:
        t = unicodedata.normalize("NFC", text)
        if ZWJ in t or ZWNJ in t:
            if ZWJ in t:
                for k, v in JOINER_SEQS.items():
                    if k in t:
                        t = t.replace(k, v)
            t = _ZW_RE.sub("", t)
        t = t.translate(table)
        t = unicodedata.normalize("NFC", t)
        if any(c in _SEQ_FIRST for c in t):
            for _ in range(4):
                u = _SEQ_RE.sub(lambda m: SEQ_MAP[m.group()], t)
                if u == t:
                    break
                t = u
        if "|" in t:
            t = _DDANDA_RE.sub(lambda m: m.group(1) + DOUBLE_DANDA, t)
            t = _DANDA_RE.sub(lambda m: m.group(1) + DANDA, t)
        if DANDA in t or DOUBLE_DANDA in t:
            t = _SPACE_BEFORE_DANDA_RE.sub("", t)
    if "  " in t:
        t = _SPACES_RE.sub(" ", t)
    if keep_newlines and "\n" in t:
        t = _NL_RE.sub("\n", t)
    return t.strip()
