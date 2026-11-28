"""ONNX Runtime runner for an export bundle (numpy + onnxruntime only; no torch, no onnx).

Host side: embedding lookup (x sqrt(d) already folded into the stored table), RoPE tables
(float64 -> fp32, same recipe as ``itm.model.rope``), KV cache bookkeeping,
argmax (greedy) or beam search over the slice.
Graphs: encoder (-> cross K/V), decoder step per side, sliced out-projection.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def rope_tables_np(max_len: int, head_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Same values as ``itm.model.rope.rope_tables`` (fp64 angles, fp32 output)."""
    half = head_dim // 2
    inv_freq = theta ** (-np.arange(0, half, dtype=np.float64) / half)
    ang = np.outer(np.arange(max_len, dtype=np.float64), inv_freq)
    ang = np.concatenate([ang, ang], axis=-1)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def session_options(threads: int):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    return so


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Bundle:
    """Loads a bundle dir lazily. ``verify=True`` checks every present file against the manifest."""

    def __init__(self, path, threads: int = 1, verify: bool = True):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        if verify:
            for name, sha in self.manifest["files"].items():
                f = self.path / name
                if f.exists() and _sha256(f) != sha:
                    raise ValueError(f"bundle file hash mismatch: {name}")
        self.cfg = self.manifest["config"]
        self.scheme = self.manifest["scheme"]
        self.threads = threads
        self._sessions = {}
        c = self.cfg
        self.kv, self.hd, self.d = c["dec_kv_heads"], c["head_dim"], c["d_model"]
        self.n_dec = c["dec_layers"]
        self.enc_cos, self.enc_sin = rope_tables_np(c["max_src_len"], self.hd, c["rope_theta"])
        self.dec_cos, self.dec_sin = rope_tables_np(c["max_dec_pos"], self.hd, c["rope_theta"])
        self.slice_ids = np.load(self.path / "slice_ids.npy")
        self._table = None
        self._biases: dict = {}

    # ---------------------------------------------------------------- sessions
    def session(self, name: str):
        if name not in self._sessions:
            import onnxruntime as ort
            self._sessions[name] = ort.InferenceSession(str(self.path / name), session_options(self.threads),
                                                        providers=["CPUExecutionProvider"])
        return self._sessions[name]

    # ---------------------------------------------------------------- host-side pieces
    def embed(self, ids) -> np.ndarray:
        """ids int [...] -> fp32 [..., d] (scaled embeddings, = ITMModel.embed)."""
        ids = np.asarray(ids, dtype=np.int64)
        kind = self.manifest.get("embed_table")
        if kind is None:
            raise ValueError("this bundle has no host embedding table; pass embeddings")
        if self._table is None:
            if kind == "fp32":
                self._table = (np.load(self.path / "embed.npy"), None)
            else:
                self._table = (np.load(self.path / "embed_q.npy"), np.load(self.path / "embed_scale.npy"))
        table, scale = self._table
        if scale is None:
            return table[ids]
        return table[ids].astype(np.float32) * scale[ids][..., None]

    def encode_embeds(self, x: np.ndarray, src_key_mask: np.ndarray) -> dict:
        """x fp32 [B,S,d], mask bool [B,S] -> state dict for decoding (cross K/V, mask, memory)."""
        S = x.shape[1]
        if S > self.cfg["max_src_len"]:
            raise ValueError("source longer than max_src_len")
        sess = self.session("encoder.onnx")
        outs = sess.run(None, {"x": np.ascontiguousarray(x, dtype=np.float32),
                               "src_key_mask": np.ascontiguousarray(src_key_mask, dtype=bool),
                               "rope_cos": self.enc_cos[:S], "rope_sin": self.enc_sin[:S]})
        named = dict(zip([o.name for o in sess.get_outputs()], outs, strict=True))
        B = x.shape[0]
        empty = np.zeros((B, self.kv, 0, self.hd), dtype=np.float32)
        return {"memory": named["memory"], "mask": np.ascontiguousarray(src_key_mask, dtype=bool),
                "cross": [(named[f"cross_k_{i}"], named[f"cross_v_{i}"]) for i in range(self.n_dec)],
                "past": [(empty, empty) for _ in range(self.n_dec)], "pos": 0}

    def step_embeds(self, x: np.ndarray, state: dict, side: int) -> np.ndarray:
        """x fp32 [B,1,d] at position state['pos'] -> h [B,d]; updates the self K/V cache in place."""
        pos = state["pos"]
        if pos >= self.cfg["max_dec_pos"]:
            raise ValueError("decoder position exceeds max_dec_pos")
        feeds = {"x": np.ascontiguousarray(x, dtype=np.float32), "src_key_mask": state["mask"],
                 "rope_cos": self.dec_cos[pos:pos + 1], "rope_sin": self.dec_sin[pos:pos + 1]}
        for i in range(self.n_dec):
            feeds[f"past_k_{i}"], feeds[f"past_v_{i}"] = state["past"][i]
            feeds[f"cross_k_{i}"], feeds[f"cross_v_{i}"] = state["cross"][i]
        sess = self.session(f"decoder_side{side}.onnx")
        outs = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feeds), strict=True))
        state["past"] = [(outs[f"present_k_{i}"], outs[f"present_v_{i}"]) for i in range(self.n_dec)]
        state["pos"] = pos + 1
        return outs["h"]

    def outproj(self, h: np.ndarray) -> np.ndarray:
        """h [B,d] -> logits [B,n] over ``slice_ids``."""
        return self.session("outproj.onnx").run(None, {"h": np.ascontiguousarray(h, dtype=np.float32)})[0]

    # ---------------------------------------------------------------- id-level decoding
    def mask_bias(self, allowed_ids) -> np.ndarray | None:
        """Host-side output mask: fp32 [n] additive bias over the slice, 0 at allowed ids, -inf elsewhere
        (= ``apply_output_mask`` on the torch logits). ``None`` -> no mask (the slice alone). Cached per id set."""
        if allowed_ids is None:
            return None
        allowed = np.unique(np.asarray(list(allowed_ids), dtype=np.int64))
        key = allowed.tobytes()
        if key not in self._biases:
            pos = np.searchsorted(self.slice_ids, allowed[np.isin(allowed, self.slice_ids)])
            if pos.size == 0:
                raise ValueError("no allowed id is in the bundle's out-projection slice")
            bias = np.full(self.slice_ids.size, -np.inf, dtype=np.float32)
            bias[pos] = 0.0
            self._biases[key] = bias
        return self._biases[key]

    def greedy(self, src_ids, tag_id: int, side: int, max_len: int, *, eos_id: int,
               allowed_ids=None) -> np.ndarray:
        """Same contract as ``ITMModel.greedy_decode`` with output_mask = the bundle's slice, intersected with
        ``allowed_ids`` when given (host-side bias, ``mask_bias``)."""
        if not 1 <= max_len <= self.cfg["max_dec_pos"]:
            raise ValueError("max_len must be in [1, max_dec_pos]")
        src_ids = np.asarray(src_ids, dtype=np.int64)
        pad = self.cfg["pad_id"]
        if eos_id not in set(self.slice_ids.tolist()):
            raise ValueError("slice must contain eos_id")
        bias = self.mask_bias(allowed_ids)
        if bias is not None and bias[int(np.searchsorted(self.slice_ids, eos_id))] != 0.0:
            raise ValueError("allowed_ids must contain eos_id")
        state = self.encode_embeds(self.embed(src_ids), src_ids != pad)
        B = src_ids.shape[0]
        tok = np.full((B,), tag_id, dtype=np.int64)
        out = np.full((B, max_len), pad, dtype=np.int64)
        finished = np.zeros(B, dtype=bool)
        for t in range(max_len):
            logits = self.outproj(self.step_embeds(self.embed(tok[:, None]), state, side))
            if bias is not None:
                logits = logits + bias
            nxt = self.slice_ids[logits.argmax(-1)]
            nxt = np.where(finished, pad, nxt)
            out[:, t] = nxt
            finished |= nxt == eos_id
            if finished.all():
                return out[:, : t + 1]
            tok = nxt
        return out

    def beam(self, src_ids, tag_id: int, side: int, max_len: int, *, eos_id: int, beam: int = 5,
             len_penalty: float = 1.0, allowed_ids=None, return_scores: bool = False):
        """Beam search over the bundle with the same rules as ``ITMModel.beam_decode`` (fairseq
        ``SequenceGenerator``): log-softmax over the masked slice logits, top ``2*beam`` per sentence over beam x
        slice, eos finalised only within the first ``beam`` ranks with score / len**len_penalty (len incl. eos),
        the next ``beam`` non-eos candidates continue, a sentence is done at ``beam`` finalised hypotheses, pad
        never generated; at ``max_len`` the live beams compete without an eos term (so beam 1 == ``greedy``).
        Works in slice-index space, so any slice that holds every allowed id decodes like the full vocabulary.
        Within the selected top 2*beam, equal scores rank by the lower flat index (torch leaves tie order
        unspecified); which of several values tied exactly at the 2*beam boundary is kept is arbitrary.
        int8 note: the beam rows of a sentence share one decoder call, so per-tensor activation quantisation
        sees all of them (as batching does). Returns int64 [B, L] like ``greedy`` (+ fp32 [B] normalised
        scores with ``return_scores``)."""
        K = int(beam)
        if K < 1:
            raise ValueError("beam must be >= 1")
        if not 1 <= max_len <= self.cfg["max_dec_pos"]:
            raise ValueError("max_len must be in [1, max_dec_pos]")
        sl = self.slice_ids
        n = int(sl.size)
        if n < 2 * K:
            raise ValueError("out-projection slice must have >= 2 * beam rows")
        eos_pos = int(np.searchsorted(sl, eos_id))
        if eos_pos >= n or sl[eos_pos] != eos_id:
            raise ValueError("slice must contain eos_id")
        bias = self.mask_bias(allowed_ids)
        if bias is not None and bias[eos_pos] != 0.0:
            raise ValueError("allowed_ids must contain eos_id")
        pad = self.cfg["pad_id"]
        pad_pos = int(np.searchsorted(sl, pad))
        ban_pad = pad != eos_id and pad_pos < n and sl[pad_pos] == pad
        src_ids = np.asarray(src_ids, dtype=np.int64)
        B = src_ids.shape[0]
        st = self.encode_embeds(self.embed(src_ids), src_ids != pad)
        rep = lambda a: np.repeat(a, K, axis=0)  # noqa: E731  (row b*K + k = beam k of sentence b)
        state = {"memory": rep(st["memory"]), "mask": rep(st["mask"]), "pos": 0,
                 "cross": [(rep(k), rep(v)) for k, v in st["cross"]],
                 "past": [(rep(k), rep(v)) for k, v in st["past"]]}
        tok = np.full((B * K,), tag_id, dtype=np.int64)
        scores = np.full((B, K), -np.inf, dtype=np.float32)
        scores[:, 0] = 0.0  # step 0: every beam is the same prefix; expand beam 0 only
        tokens = np.full((B * K, max_len), pad, dtype=np.int64)
        base = (np.arange(B) * K)[:, None]
        finals: list[list] = [[] for _ in range(B)]
        done = [False] * B
        for t in range(max_len):
            logits = self.outproj(self.step_embeds(self.embed(tok[:, None]), state, side)).astype(np.float32)
            if bias is not None:
                logits = logits + bias
            m = logits.max(-1, keepdims=True)
            lp = logits - m - np.log(np.exp(logits - m).sum(-1, keepdims=True))
            if ban_pad:
                lp[:, pad_pos] = -np.inf
            cand = (scores.reshape(-1, 1) + lp).reshape(B, K * n)
            part = np.argpartition(-cand, 2 * K - 1, axis=1)[:, :2 * K]
            pv = np.take_along_axis(cand, part, 1)
            order = np.lexsort((part, -pv), axis=1)  # value desc, then flat index asc (within the top 2K)
            top_i = np.take_along_axis(part, order, 1)
            top_v = np.take_along_axis(pv, order, 1)
            beam_i, pos_i = top_i // n, top_i % n
            is_eos = pos_i == eos_pos
            fin = is_eos[:, :K] & np.isfinite(top_v[:, :K])
            for b, r in zip(*np.nonzero(fin)):  # row-major: rank order within a sentence
                if done[b]:
                    continue
                pre = tokens[b * K + beam_i[b, r], :t].tolist()
                finals[b].append((float(top_v[b, r]) / float(t + 1) ** len_penalty, pre + [eos_id]))
                if len(finals[b]) >= K:
                    done[b] = True
            if all(done):
                break
            # continue with the first K non-eos candidates in rank order (at most K eos among 2K)
            sel = np.sort(np.argsort(is_eos, axis=1, kind="stable")[:, :K], axis=1)
            new_beam = np.take_along_axis(beam_i, sel, 1)
            new_tok = sl[np.take_along_axis(pos_i, sel, 1)]
            scores = np.take_along_axis(top_v, sel, 1)
            flat = (base + new_beam).reshape(-1)
            tokens = tokens[flat]
            tokens[:, t] = new_tok.reshape(-1)
            state["past"] = [(k[flat], v[flat]) for k, v in state["past"]]
            tok = new_tok.reshape(-1)
        else:  # max_len reached: live beams of unfinished sentences compete without an eos
            for b in range(B):
                if done[b]:
                    continue
                for k in range(K):
                    if np.isfinite(scores[b, k]):
                        finals[b].append((float(scores[b, k]) / float(max_len) ** len_penalty,
                                          tokens[b * K + k].tolist()))
        best = [max(f, key=lambda x: x[0]) for f in finals]  # max keeps the first of equal scores
        L = max(len(s) for _, s in best)
        out = np.full((B, L), pad, dtype=np.int64)
        for b, (_, seq) in enumerate(best):
            out[b, :len(seq)] = seq
        if return_scores:
            return out, np.asarray([s for s, _ in best], dtype=np.float32)
        return out

    def teacher_forced(self, x_src: np.ndarray, src_key_mask: np.ndarray, x_tgt: np.ndarray,
                       side: int) -> np.ndarray:
        """Embeddings in, slice logits out: x_tgt [B,T,d] -> logits [B,T,n] (positions 0..T-1)."""
        state = self.encode_embeds(x_src, src_key_mask)
        rows = [self.outproj(self.step_embeds(x_tgt[:, t:t + 1], state, side)) for t in range(x_tgt.shape[1])]
        return np.stack(rows, axis=1)


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine over the last axis (float64)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, a.shape[-1])
    b = np.asarray(b, dtype=np.float64).reshape(-1, b.shape[-1])
    num = (a * b).sum(-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return num / np.maximum(den, 1e-300)
