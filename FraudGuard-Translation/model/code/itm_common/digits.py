"""Native <-> ASCII digit maps.

Policy:
- The normaliser maps every native Indic digit (and full-width / Arabic-Indic digits) to ASCII.
  Training text, tokenizer text and eval references therefore only ever contain ASCII digits.
- The number *format* (grouping commas, decimals) is left exactly as written.
- Native digits on output are a deterministic post-processing flag: ``to_native(text, lang)``.
- The data pipeline records whether the raw Indic side used native digits (``xx_native_digits``).
"""

from __future__ import annotations

from .scripts import LANG_SCRIPT

# Zero code point of each script's digit block (digits are zero..zero+9).
DIGIT_ZERO: dict[str, int] = {
    "Deva": 0x0966,
    "Beng": 0x09E6,
    "Guru": 0x0A66,
    "Gujr": 0x0AE6,
    "Orya": 0x0B66,
    "Taml": 0x0BE6,
    "Telu": 0x0C66,
    "Knda": 0x0CE6,
    "Mlym": 0x0D66,
}
_EXTRA_ZEROS = (0xFF10, 0x0660, 0x06F0)  # full-width, Arabic-Indic, extended Arabic-Indic

TO_ASCII: dict[int, int] = {}
for _z in list(DIGIT_ZERO.values()) + list(_EXTRA_ZEROS):
    for _i in range(10):
        TO_ASCII[_z + _i] = ord("0") + _i

NATIVE_DIGIT_CPS = frozenset(z + i for z in DIGIT_ZERO.values() for i in range(10))


def to_ascii(text: str) -> str:
    return text.translate(TO_ASCII)


def has_native_digits(text: str) -> bool:
    return any(ord(c) in NATIVE_DIGIT_CPS for c in text)


def native_table(lang: str) -> dict[int, int]:
    script = LANG_SCRIPT[lang]
    if script not in DIGIT_ZERO:
        return {}
    z = DIGIT_ZERO[script]
    return {ord("0") + i: z + i for i in range(10)}


def to_native(text: str, lang: str) -> str:
    """Post-processing flag: ASCII digits -> the language's native digits (identity for en)."""
    t = native_table(lang)
    return text.translate(t) if t else text
