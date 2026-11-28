"""Translators: one ``translate`` contract over the fp32 torch checkpoint and the ONNX export bundle.

``translate(batch, tag_id, side, max_len, allowed_ids)``: ``batch`` = list of source id lists that already
carry the layout ``[target tag] + ids + [eos]``; returns one generated id list per row, cut at the first eos
(eos excluded). Greedy decoding by default (torch: `beam` > 1 = fairseq-style beam search, `ITMModel.beam_decode`),
single-thread CPU by default (torch: `device` cuda / cuda:N; ONNX: `beam` > 1 = ``Bundle.beam``).
Torch applies the per-target output mask (``allowed_ids``); the ONNX bundle applies the same mask host-side over its
out-projection slice (``slice_ids``;
bundles from ``itm.export.convert`` use the full vocabulary, so they decode like torch).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol


class Translator(Protocol):
    kind: str
    pad_id: int
    eos_id: int
    max_src_len: int
    max_dec_pos: int

    def translate(self, batch: list[list[int]], tag_id: int, side: int, max_len: int,
                  allowed_ids: list[int] | None = None) -> list[list[int]]: ...

    def describe(self) -> dict: ...


def _pad(batch: list[list[int]], pad_id: int):
    import numpy as np

    width = max(len(r) for r in batch)
    arr = np.full((len(batch), width), pad_id, dtype=np.int64)
    for i, r in enumerate(batch):
        arr[i, :len(r)] = r
    return arr


def _cut(row, eos_id: int, pad_id: int) -> list[int]:
    out = []
    for t in row:
        t = int(t)
        if t == eos_id or t == pad_id:
            break
        out.append(t)
    return out


class TorchTranslator:
    kind = "torch-fp32"

    def __init__(self, model, eos_id: int, threads: int = 1, device: str = "cpu", beam: int = 1,
                 len_penalty: float = 1.0):
        import torch

        if beam < 1:
            raise ValueError("beam must be >= 1")
        torch.set_num_threads(threads)
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.beam, self.len_penalty = int(beam), float(len_penalty)
        self.pad_id = model.cfg.pad_id
        self.eos_id = eos_id
        self.max_src_len = model.cfg.max_src_len
        self.max_dec_pos = model.cfg.max_dec_pos
        self.threads = threads
        self._masks: dict[tuple, object] = {}

    @classmethod
    def from_checkpoint(cls, path: str | Path, eos_id: int, threads: int = 1, device: str = "cpu", beam: int = 1,
                        len_penalty: float = 1.0) -> TorchTranslator:
        """``path`` = a checkpoint dir (itm.train.ckpt layout: model.safetensors) or the .safetensors file."""
        from itm.model import ITMConfig, ITMModel
        from itm.train.ckpt import load_weights

        p = Path(path)
        wf = p / "model.safetensors" if p.is_dir() else p
        sd, meta = load_weights(wf)
        if "model_config" not in meta:
            raise ValueError(f"{wf}: no model_config in the safetensors metadata")
        model = ITMModel(ITMConfig.from_dict(json.loads(meta["model_config"])))
        res = model.load_state_dict(sd, strict=True)
        if res.missing_keys or res.unexpected_keys:
            raise ValueError("checkpoint does not match the model (missing/unexpected keys)")
        t = cls(model, eos_id, threads, device, beam, len_penalty)
        t._meta = {"code_version": meta.get("code_version"), "weights": str(wf)}
        return t

    def describe(self) -> dict:
        return {"kind": self.kind, "threads": self.threads, "params": self.model.num_params(),
                "device": str(self.device), "beam": self.beam, "len_penalty": self.len_penalty,
                **getattr(self, "_meta", {})}

    def translate(self, batch, tag_id, side, max_len, allowed_ids=None):
        import torch

        from itm.model import output_mask_from_ids

        mask = None
        if allowed_ids is not None:
            key = (tuple(allowed_ids[:8]), len(allowed_ids), side)
            if key not in self._masks:
                self._masks[key] = output_mask_from_ids(self.model.cfg.vocab_size, allowed_ids, self.device)
            mask = self._masks[key]
        src = torch.from_numpy(_pad(batch, self.pad_id)).to(self.device)
        with torch.inference_mode():
            if self.beam == 1:
                out = self.model.greedy_decode(src, tag_id, side, max_len, mask, eos_id=self.eos_id)
            else:
                out = self.model.beam_decode(src, tag_id, side, max_len, mask, eos_id=self.eos_id, beam=self.beam,
                                             len_penalty=self.len_penalty)
            out = out.cpu()
        return [_cut(r.tolist(), self.eos_id, self.pad_id) for r in out]


class OnnxTranslator:
    kind = "onnx"

    def __init__(self, bundle_dir: str | Path, eos_id: int, threads: int = 1, verify: bool = True, beam: int = 1,
                 len_penalty: float = 1.0):
        from itm.export.runner import Bundle

        if beam < 1:
            raise ValueError("beam must be >= 1")
        self.beam, self.len_penalty = int(beam), float(len_penalty)
        self.bundle = Bundle(bundle_dir, threads=threads, verify=verify)
        c = self.bundle.cfg
        self.pad_id, self.eos_id = c["pad_id"], eos_id
        self.max_src_len, self.max_dec_pos = c["max_src_len"], c["max_dec_pos"]
        self.threads = threads
        self.kind = "onnx-" + str(self.bundle.scheme)

    def describe(self) -> dict:
        return {"kind": self.kind, "threads": self.threads, "bundle_scheme": self.bundle.scheme,
                "bundle_files_sha256": self.bundle.manifest.get("files"),
                "out_slice_rows": len(self.bundle.slice_ids), "output_mask": "host_side", "beam": self.beam,
                "len_penalty": self.len_penalty}

    def translate(self, batch, tag_id, side, max_len, allowed_ids=None):
        src = _pad(batch, self.pad_id)
        if self.beam == 1:
            out = self.bundle.greedy(src, tag_id, side, max_len, eos_id=self.eos_id, allowed_ids=allowed_ids)
        else:
            out = self.bundle.beam(src, tag_id, side, max_len, eos_id=self.eos_id, beam=self.beam,
                                   len_penalty=self.len_penalty, allowed_ids=allowed_ids)
        return [_cut(r.tolist(), self.eos_id, self.pad_id) for r in out]


def is_onnx_bundle(path: str | Path) -> bool:
    p = Path(path)
    return p.is_dir() and (p / "manifest.json").exists() and (p / "slice_ids.npy").exists()
