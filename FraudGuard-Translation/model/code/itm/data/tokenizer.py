"""Runtime tokenizer API. Used by training-data packing, eval and inference.

Works from just the ``tok-v1`` files in one directory: ``spm.model``, ``tokenizer.json`` and
``masks.json`` (``spm.vocab``, ``fertility.json`` and ``coverage.json`` are reports only).
Pure apart from sentencepiece (tested with sentencepiece 0.2.2).

    tok = load(directory)
    tok.encode(text) -> list[int]       # raw ids: never a tag, eos or pad (text is already normalised)
    tok.encode_batch(texts) -> list[list[int]]
    tok.decode(ids) -> str              # pad / eos / tag ids are dropped first
    tok.spec                            # the tokenizer.json dict (``tokenizer`` block of the packed-data spec + extras)
    tok.allowed_ids(lang) -> list[int]  # per-target output mask (sorted ids)
    tok.tag_id(lang) -> int             # <2xx> target tag

Tags, pad and eos are SentencePiece CONTROL symbols, so encoding text can never produce them, even if
the text contains the literal string ``<2hi>``. Placeholders (``<U1>`` ...) are USER_DEFINED symbols:
they are always one piece when they appear in the text.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

FORMAT = "itm-tokenizer-v1"
MASKS_FORMAT = "itm-masks-v1"
MODEL_FILE = "spm.model"
SPEC_FILE = "tokenizer.json"
MASKS_FILE = "masks.json"
LANGS = ("en", "hi", "ta", "bn", "te", "ml", "gu", "pa", "kn", "mr", "as", "or")


class TokenizerError(ValueError):
    """The tok-v1 files are inconsistent (the message names fields only)."""


def tag_piece(lang: str) -> str:
    return f"<2{lang}>"


def expand_ranges(ranges) -> list[int]:
    out: list[int] = []
    for lo, hi in ranges:
        out.extend(range(int(lo), int(hi) + 1))
    return out


def compress_ranges(ids) -> list[list[int]]:
    """Sorted unique ids -> inclusive [lo, hi] runs."""
    out: list[list[int]] = []
    for i in sorted({int(x) for x in ids}):
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


class Tokenizer:
    def __init__(self, model_bytes: bytes, spec: dict, masks: dict):
        import sentencepiece as spm

        self._sp = spm.SentencePieceProcessor(model_proto=model_bytes)
        self._spec = spec
        self.vocab_size = int(spec["vocab_size"])
        self.pad_id, self.eos_id, self.unk_id = int(spec["pad_id"]), int(spec["eos_id"]), int(spec["unk_id"])
        self.tags = {str(k): int(v) for k, v in spec["tags"].items()}
        self._masks = {lang: tuple(expand_ranges(m["ranges"])) for lang, m in masks["langs"].items()}
        self._drop = frozenset([self.pad_id, self.eos_id, *self.tags.values()])
        self._check()

    def _check(self):
        sp = self._sp
        problems = []
        if sp.get_piece_size() != self.vocab_size:
            problems.append("vocab_size")
        if (sp.pad_id(), sp.eos_id(), sp.unk_id()) != (self.pad_id, self.eos_id, self.unk_id):
            problems.append("special_ids")
        if self.pad_id == self.eos_id or {self.pad_id, self.eos_id} & set(self.tags.values()):
            problems.append("pad_eos_tags_overlap")
        if sorted(self.tags) != sorted(LANGS) or len(set(self.tags.values())) != len(LANGS):
            problems.append("tags")
        for lang, i in self.tags.items():
            if sp.piece_to_id(tag_piece(lang)) != i or not sp.is_control(i):
                problems.append("tag:" + lang)
        for piece, i in (self._spec.get("placeholder_ids") or {}).items():
            if sp.piece_to_id(piece) != int(i) or sp.is_control(int(i)) or sp.is_unknown(int(i)):
                problems.append("placeholder_ids")
                break
        if sorted(self._masks) != sorted(LANGS):
            problems.append("mask_langs")
        byte_ids = set(range(int(self._spec["byte_ids"][0]), int(self._spec["byte_ids"][1]) + 1)) \
            if self._spec.get("byte_ids") else set()
        ph_ids = {int(i) for i in (self._spec.get("placeholder_ids") or {}).values()}
        for lang, ids in self._masks.items():
            got = set(ids)
            sorted_unique = all(a < b for a, b in itertools.pairwise(ids))
            if not sorted_unique or not (byte_ids | ph_ids | {self.eos_id}) <= got \
                    or (self._drop - {self.eos_id}) & got or self.unk_id in got \
                    or (ids and not 0 <= ids[0] <= ids[-1] < self.vocab_size):
                problems.append("mask:" + lang)
        if problems:
            raise TokenizerError(",".join(problems))

    @property
    def spec(self) -> dict:
        return json.loads(json.dumps(self._spec))

    def encode(self, text: str) -> list[int]:
        return list(self._sp.encode(text, out_type=int))

    def encode_batch(self, texts, num_threads: int | None = None) -> list[list[int]]:
        kw = {} if num_threads is None else {"num_threads": int(num_threads)}
        return [list(x) for x in self._sp.encode(list(texts), out_type=int, **kw)]

    def decode(self, ids) -> str:
        return self._sp.decode([int(i) for i in ids if int(i) not in self._drop])

    def allowed_ids(self, lang: str) -> list[int]:
        return list(self._masks[lang])

    def tag_id(self, lang: str) -> int:
        return self.tags[lang]

    def id_to_piece(self, i: int) -> str:
        return self._sp.id_to_piece(int(i))

    def piece_to_id(self, piece: str) -> int:
        return int(self._sp.piece_to_id(piece))


def load(directory, verify: bool = True) -> Tokenizer:
    """Load a tok-v1 directory. ``verify`` checks the spm.model sha256 against tokenizer.json."""
    d = Path(directory)
    spec = json.loads((d / SPEC_FILE).read_text(encoding="utf-8"))
    if spec.get("format") != FORMAT:
        raise TokenizerError("format")
    model = (d / spec.get("model_file", MODEL_FILE)).read_bytes()
    if verify and hashlib.sha256(model).hexdigest() != spec.get("sha256"):
        raise TokenizerError("sha256")
    masks = json.loads((d / spec.get("masks_file", MASKS_FILE)).read_text(encoding="utf-8"))
    if masks.get("format") != MASKS_FORMAT or int(masks.get("vocab_size", -1)) != int(spec["vocab_size"]):
        raise TokenizerError("masks_format")
    if masks.get("model_sha256") != spec.get("sha256"):
        raise TokenizerError("masks_model_sha256")
    return Tokenizer(model, spec, masks)
