"""itm_common: the shared, pure, deterministic text + data layer of indic_translate_mini.

``content_hash()`` = sha256 over this package's own source files (sorted by name); it is recorded
in the provenance of the data and training pipeline. ``normaliser_hash()`` covers only the files
that decide normalised text (normalise, digits, scripts) plus the Unicode data version.
"""

from __future__ import annotations

import hashlib
import unicodedata
from pathlib import Path

VERSION = "itm-common-v1"
_PKG = Path(__file__).resolve().parent
_NORMALISER_FILES = ("normalise.py", "digits.py", "scripts.py")


def _hash_files(names: list[str], extra: str) -> str:
    h = hashlib.sha256()
    h.update(extra.encode())
    for name in sorted(names):
        h.update(b"\0" + name.encode() + b"\0")
        h.update((_PKG / name).read_bytes())
    return h.hexdigest()


def content_hash() -> str:
    names = sorted(p.name for p in _PKG.glob("*.py"))
    return _hash_files(names, VERSION)


def normaliser_hash() -> str:
    from .normalise import NORMALISER_VERSION

    return _hash_files(list(_NORMALISER_FILES), f"{NORMALISER_VERSION}|unicode={unicodedata.unidata_version}")


def provenance() -> dict:
    # this is the package's own hash
    return {"itm_common_version": VERSION, "itm_common_content_hash": content_hash(),
            "normaliser_hash": normaliser_hash(), "unicode_version": unicodedata.unidata_version}
