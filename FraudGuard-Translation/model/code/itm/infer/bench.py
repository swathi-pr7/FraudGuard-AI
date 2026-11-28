"""End-to-end latency / throughput of ``itm.infer``. Prints JSON only (timings, counts; no text).

``python -m itm.infer.bench --model BUNDLE --input sents.txt --src en --tgt hi [--threads 1,4] [--beams 1,5]``
Input lines are bucketed by source tokens: ``short`` (<= --short-max) and ``long`` (>= --long-min); the first
``--n`` of each bucket are translated one at a time (batch 1) after ``--warmup`` calls.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

from .engine import Translator, find_tokenizer, load_backend


def _buckets(lines, tok, short_max, long_min, n):
    sized = [(len(tok.encode(t)), t) for t in lines if t.strip()]
    return {"short": [t for k, t in sized if k <= short_max][:n], "long": [t for k, t in sized if k >= long_min][:n]}


def run(model, tokenizer, lines, src, tgt, threads=(1, 4), beams=(1, 5), n=50, warmup=3, short_max=20,
        long_min=45, tok=None) -> dict:
    if tok is None:
        from itm.data import tokenizer as T

        tok = T.load(find_tokenizer(model, tokenizer))
    rows, setup = [], {}
    buckets = _buckets(lines, tok, short_max, long_min, n)
    for th in threads:
        for bm in beams:
            # split=False: one sentence = one segment, so the timing is not changed by the sentence splitter
            tr = Translator(load_backend(model, tok.eos_id, threads=th, beam=bm), tok, split=False)
            setup.setdefault(f"t{th}_b{bm}", tr.describe())
            for name, sents in buckets.items():
                if not sents:
                    continue
                for s in sents[:warmup]:
                    tr.translate(s, src, tgt)
                ms, out_tok, src_tok = [], 0, 0
                for s in sents:
                    t0 = time.perf_counter()
                    segs = [x for line in tr.segments(s, src) for x in line]
                    hyps = tr.translate_ids(segs, tgt) if segs else []
                    for h in hyps:
                        tok.decode(h)
                    ms.append(1000 * (time.perf_counter() - t0))
                    out_tok += sum(len(h) for h in hyps)  # generated ids, not re-encoded text
                    src_tok += sum(len(x) for x in segs)
                total_s = sum(ms) / 1000
                rows.append({"threads": th, "beam": bm, "bucket": name, "n": len(sents),
                             "src_tokens_mean": round(src_tok / len(sents), 1),
                             "out_tokens_mean": round(out_tok / len(sents), 1),
                             "ms_mean": round(statistics.fmean(ms), 1), "ms_p50": round(statistics.median(ms), 1),
                             "ms_p90": round(sorted(ms)[int(0.9 * (len(ms) - 1))], 1),
                             "sent_per_s": round(len(sents) / total_s, 2),
                             "out_tok_per_s": round(out_tok / total_s, 1)})
    import onnxruntime as ort

    return {"format": "itm-infer-bench-v1", "direction": f"{src}-{tgt}", "model": str(model),
            "split": False, "setup": setup,
            "host": {"machine": platform.machine(), "processor": platform.processor(), "system": platform.system(),
                     "python": platform.python_version(), "onnxruntime": ort.__version__},
            "rows": rows}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m itm.infer.bench", description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer")
    p.add_argument("--input", required=True, help="UTF-8 source sentences, one per line")
    p.add_argument("--src", required=True)
    p.add_argument("--tgt", required=True)
    p.add_argument("--threads", default="1,4")
    p.add_argument("--beams", default="1,5")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--short-max", type=int, default=20)
    p.add_argument("--long-min", type=int, default=45)
    p.add_argument("--out", help="write the JSON here too")
    a = p.parse_args(argv)
    lines = open(a.input, encoding="utf-8").read().splitlines()
    rep = run(a.model, a.tokenizer, lines, a.src, a.tgt, [int(x) for x in a.threads.split(",")],
              [int(x) for x in a.beams.split(",")], a.n, a.warmup, a.short_max, a.long_min)
    text = json.dumps(rep, indent=1)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
