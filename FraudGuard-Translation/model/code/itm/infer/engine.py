"""Text-in, text-out translator over an export bundle (int8 / fp32 ONNX) or the fp32 torch checkpoint.

Same per-segment pipeline as the eval (``itm.eval.run.eval_direction``): shared normaliser on the source,
tokenizer, ``[target tag] ids [eos]``, per-target output mask, decoder side 0 for English / 1 for Indic targets,
``max_len = max(8, min(max_dec_pos, ceil(len * max_new_factor) + 8))`` per batch, decode, strip. On top of the eval:
lines are kept, each line is split into sentences, sentences longer than the encoder budget are chunked, and
segments are batched longest first. With ``split=True`` (default) a multi-sentence line is encoded sentence by
sentence, so its hypothesis differs from the eval's whole-line one; ``split=False`` reproduces the eval exactly on
lines that fit the encoder. Shapes, sides and limits come from the bundle manifest / checkpoint config,
never from constants, so a retrained or widened checkpoint runs unchanged.
"""
from __future__ import annotations

import math
from pathlib import Path

from itm_common.digits import to_native
from itm_common.normalise import normalise

from .text import chunk_ids, split_sentences

LANGS = ("en", "hi", "ta", "bn", "te", "ml", "gu", "pa", "kn", "mr", "as", "or")


def check_direction(src: str, tgt: str) -> None:
    if src not in LANGS or tgt not in LANGS:
        raise ValueError(f"unknown language: {src}-{tgt} (known: {', '.join(LANGS)})")
    if src == tgt or "en" not in (src, tgt):
        raise ValueError(f"unsupported direction {src}-{tgt}: the model translates English <-> Indic only")


def find_tokenizer(model: str | Path, tokenizer: str | Path | None) -> Path:
    """``tokenizer`` if given, else ``<model>/tokenizer`` (the release layout), else ``<model dir>/tokenizer``."""
    if tokenizer is not None:
        return Path(tokenizer)
    m = Path(model)
    for cand in (m / "tokenizer", m.parent / "tokenizer"):
        if (cand / "tokenizer.json").exists():
            return cand
    raise FileNotFoundError("no tokenizer dir given and none found next to the model (expected <model>/tokenizer)")


def load_backend(model: str | Path, eos_id: int, *, threads: int = 1, beam: int = 5, len_penalty: float = 1.0,
                 backend: str = "auto", verify: bool = True):
    """An ``itm.eval.translate`` translator: ONNX bundle dir -> ``OnnxTranslator`` (numpy + onnxruntime),
    else the torch checkpoint (needs torch)."""
    from itm.eval.translate import OnnxTranslator, TorchTranslator, is_onnx_bundle

    if backend == "auto":
        backend = "onnx" if is_onnx_bundle(model) else "torch"
    if backend == "onnx":
        return OnnxTranslator(model, eos_id, threads, verify=verify, beam=beam, len_penalty=len_penalty)
    if backend == "torch":
        return TorchTranslator.from_checkpoint(model, eos_id, threads, "cpu", beam, len_penalty)
    raise ValueError(f"unknown backend {backend!r}")


def check_pair(backend, tok) -> None:
    """Refuse a tokenizer that does not belong to the model (vocab size, pad id; eos + every tag in the
    bundle's out-projection slice), instead of decoding silent garbage."""
    if hasattr(backend, "bundle"):
        cfg, ids = backend.bundle.cfg, set(backend.bundle.slice_ids.tolist())
    else:
        cfg, ids = backend.model.cfg.to_dict(), None
    if int(tok.vocab_size) != int(cfg["vocab_size"]) or int(tok.pad_id) != int(cfg["pad_id"]):
        raise ValueError("tokenizer does not match the model (vocab_size / pad_id)")
    if ids is not None:
        need = {int(tok.eos_id), *(int(tok.tag_id(lang)) for lang in LANGS)}
        if not need <= ids:
            raise ValueError("tokenizer eos / language tags are not in the bundle's out-projection slice")


class Translator:
    """``Translator.load(model_dir).translate(text_or_texts, src="en", tgt="hi")``.

    ``backend`` = an ``itm.eval.translate`` translator (``translate(batch, tag_id, side, max_len, allowed_ids)``,
    ``max_src_len``, ``max_dec_pos``, ``kind``); ``tok`` = a tok-v1 tokenizer (``itm.data.tokenizer``).
    ``batch_size`` default: 1 for ONNX (int8 activation scales are per call, so batch 1 reproduces the
    eval numbers exactly), 16 for torch. ``split=False`` keeps each line whole (only over-long lines are chunked).
    """

    def __init__(self, backend, tok, *, batch_size: int | None = None, max_new_factor: float = 2.0,
                 split: bool = True, native_digits: bool = False, max_src_tokens: int | None = None):
        self.backend, self.tok = backend, tok
        self.batch_size = int(batch_size if batch_size is not None else (1 if backend.kind.startswith("onnx") else 16))
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.max_new_factor = float(max_new_factor)
        self.split, self.native_digits = bool(split), bool(native_digits)
        cap = backend.max_src_len - 2  # room for the tag and eos
        self.budget = min(cap, int(max_src_tokens)) if max_src_tokens else cap
        if self.budget < 1:
            raise ValueError("source token budget must be >= 1")

    @classmethod
    def load(cls, model: str | Path, tokenizer: str | Path | None = None, *, beam: int = 5, len_penalty: float = 1.0,
             threads: int = 1, backend: str = "auto", verify: bool = True, **kw) -> Translator:
        from itm.data import tokenizer as T

        tok = T.load(find_tokenizer(model, tokenizer))
        be = load_backend(model, tok.eos_id, threads=threads, beam=beam, len_penalty=len_penalty, backend=backend,
                          verify=verify)
        check_pair(be, tok)
        return cls(be, tok, **kw)

    def describe(self) -> dict:
        return {**self.backend.describe(), "batch_size": self.batch_size, "split": self.split,
                "max_new_factor": self.max_new_factor, "src_token_budget": self.budget}

    # ------------------------------------------------------------------ text -> segments
    def segments(self, text: str, src: str) -> list[list[list[int]]]:
        """One entry per input line: the token-id segments of that line (empty list = blank line)."""
        out = []
        for line in text.split("\n"):
            norm = normalise(line, src)
            pieces = split_sentences(norm) if self.split else ([norm] if norm else [])
            segs = []
            for p in pieces:
                segs += [ids for ids in chunk_ids(p, self.tok.encode, self.budget) if ids]
            out.append(segs)
        return out

    def translate_ids(self, segs: list[list[int]], tgt: str) -> list[list[int]]:
        """Source id lists (no tag / eos) -> generated id lists, batched longest first (as the eval)."""
        tag, side = self.tok.tag_id(tgt), 0 if tgt == "en" else 1
        allowed = list(self.tok.allowed_ids(tgt))
        rows = [[tag, *s[:self.budget], self.tok.eos_id] for s in segs]
        order = sorted(range(len(rows)), key=lambda i: -len(rows[i]))
        hyps: list = [None] * len(rows)
        for b in range(0, len(order), self.batch_size):
            idx = order[b:b + self.batch_size]
            longest = max(len(rows[i]) for i in idx)
            max_len = max(8, min(self.backend.max_dec_pos, math.ceil(longest * self.max_new_factor) + 8))
            for i, o in zip(idx, self.backend.translate([rows[i] for i in idx], tag, side, max_len, allowed)):
                hyps[i] = o
        return hyps

    def translate(self, texts, src: str, tgt: str):
        """``str`` -> ``str``; ``list[str]`` -> ``list[str]``. Newlines in a text are kept; each line is translated
        sentence by sentence and the sentences are joined with one space."""
        check_direction(src, tgt)
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        per_text = [self.segments(t, src) for t in items]
        flat = [s for lines in per_text for segs in lines for s in segs]
        hyp_ids = iter(self.translate_ids(flat, tgt)) if flat else iter(())
        results = []
        for lines in per_text:
            out_lines = []
            for segs in lines:
                parts = [self.tok.decode(next(hyp_ids)).strip() for _ in segs]
                line = " ".join(p for p in parts if p)
                out_lines.append(to_native(line, tgt) if self.native_digits else line)
            results.append("\n".join(out_lines))
        return results[0] if single else results
