"""Per-language script tables and script-fraction helpers.

Native scripts only: no Devanagari unification. All code points are written as
integers and turned into characters with ``chr()`` (never ``\\u`` escapes
or pasted combining characters).
"""

from __future__ import annotations

import unicodedata
from collections import Counter

# ISO 15924 script code -> list of (first, last) code point ranges (inclusive).
SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "Deva": ((0x0900, 0x097F), (0xA8E0, 0xA8FF), (0x1CD0, 0x1CFF)),
    "Beng": ((0x0980, 0x09FF),),
    "Guru": ((0x0A00, 0x0A7F),),
    "Gujr": ((0x0A80, 0x0AFF),),
    "Orya": ((0x0B00, 0x0B7F),),
    "Taml": ((0x0B80, 0x0BFF), (0x11FC0, 0x11FFF)),
    "Telu": ((0x0C00, 0x0C7F),),
    "Knda": ((0x0C80, 0x0CFF),),
    "Mlym": ((0x0D00, 0x0D7F),),
    "Latn": ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F), (0x1E00, 0x1EFF)),
}

# Our 12 languages (2-letter code) -> script.
LANG_SCRIPT: dict[str, str] = {
    "en": "Latn",
    "hi": "Deva",
    "mr": "Deva",
    "bn": "Beng",
    "as": "Beng",
    "pa": "Guru",
    "gu": "Gujr",
    "or": "Orya",
    "ta": "Taml",
    "te": "Telu",
    "kn": "Knda",
    "ml": "Mlym",
}
INDIC_LANGS: tuple[str, ...] = ("as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te")
ALL_LANGS: tuple[str, ...] = ("en",) + INDIC_LANGS

# Language code tables used by the various sources.
FLORES_CODE: dict[str, str] = {
    "en": "eng_Latn", "hi": "hin_Deva", "mr": "mar_Deva", "bn": "ben_Beng", "as": "asm_Beng",
    "pa": "pan_Guru", "gu": "guj_Gujr", "or": "ory_Orya", "ta": "tam_Taml", "te": "tel_Telu",
    "kn": "kan_Knda", "ml": "mal_Mlym",
}
ISO3: dict[str, str] = {k: v.split("_")[0] for k, v in FLORES_CODE.items()}
PRALEKHA_CODE: dict[str, str] = {**ISO3, "or": "ori"}
_CODE_TO_LANG: dict[str, str] = {}
for _l in ALL_LANGS:
    for _c in (FLORES_CODE[_l], ISO3[_l], PRALEKHA_CODE[_l], _l, _l + "_IN"):
        _CODE_TO_LANG[_c.lower()] = _l
_CODE_TO_LANG["ori_orya"] = "or"


def lang_from_code(code: str) -> str | None:
    """Map a FLORES / ISO-639-3 / 2-letter / `xx_IN` code to our 2-letter code (None if unknown)."""
    return _CODE_TO_LANG.get(code.strip().lower())


def pair_of(lang: str) -> str:
    return f"en-{lang}"


# Script-specific letters that matter for checks.
AS_RA = chr(0x09F0)  # Assamese ra
AS_WA = chr(0x09F1)  # Assamese wa
BN_RA = chr(0x09B0)  # Bengali ra (not used in Assamese)
OR_WA = chr(0x0B71)  # Odia wa
DANDA = chr(0x0964)
DOUBLE_DANDA = chr(0x0965)
DANDA_SCRIPTS: tuple[str, ...] = ("Deva", "Beng", "Guru", "Orya")

_TAG = {s: chr(ord("a") + i) for i, s in enumerate(SCRIPT_RANGES)}  # script -> 1-char tag
_TAG_TO_SCRIPT = {v: k for k, v in _TAG.items()}
_OTHER_TAG = "#"
_TABLE: dict[int, str | None] | None = None


def script_of_cp(cp: int) -> str | None:
    for s, ranges in SCRIPT_RANGES.items():
        for lo, hi in ranges:
            if lo <= cp <= hi:
                return s
    return None


def _letter_table() -> dict[int, str | None]:
    """BMP translate table: letters/marks -> script tag (or '#'), everything else -> deleted."""
    global _TABLE
    if _TABLE is None:
        t: dict[int, str | None] = {}
        for cp in range(0x10000):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            cat = unicodedata.category(chr(cp))
            if cat[0] in "LM":
                s = script_of_cp(cp)
                t[cp] = _TAG[s] if s else _OTHER_TAG
            else:
                t[cp] = None
        _TABLE = t
    return _TABLE


def script_counts(text: str) -> Counter:
    """Count letters (Unicode L*/M*) per script; digits, punctuation, spaces are ignored.

    Key ``"other"`` collects letters of other scripts and any non-BMP characters.
    """
    tagged = text.translate(_letter_table())
    raw = Counter(tagged)
    out: Counter = Counter()
    for tag, n in raw.items():
        out[_TAG_TO_SCRIPT.get(tag, "other")] += n
    return out


def script_fraction(text: str, script: str) -> tuple[float, int]:
    """(fraction of letters in ``script``, number of letters). Fraction is 0.0 with no letters."""
    c = script_counts(text)
    n = sum(c.values())
    if n == 0:
        return 0.0, 0
    return c.get(script, 0) / n, n


def dominant_script(text: str) -> str | None:
    c = script_counts(text)
    if not c:
        return None
    s, _ = max(sorted(c.items()), key=lambda kv: kv[1])
    return None if s == "other" else s


def in_scripts(ch: str, scripts: tuple[str, ...]) -> bool:
    s = script_of_cp(ord(ch))
    return s in scripts
