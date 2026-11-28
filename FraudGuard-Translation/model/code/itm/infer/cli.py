"""``python -m itm.infer``: translate stdin or a file, one output line per input line."""
from __future__ import annotations

import argparse
import json
import sys
import time

from .engine import LANGS, Translator, check_direction


def parse_args(argv):
    p = argparse.ArgumentParser(prog="python -m itm.infer", description=__doc__.split("\n")[0].strip("`: "))
    p.add_argument("input", nargs="?", default="-", help="UTF-8 text file, one segment per line ('-' = stdin)")
    p.add_argument("--model", required=True, help="export bundle dir (int8 / fp32 ONNX) or a torch checkpoint")
    p.add_argument("--tokenizer", help="tok-v1 dir (default: <model>/tokenizer)")
    p.add_argument("--src", required=True, choices=LANGS)
    p.add_argument("--tgt", required=True, choices=LANGS)
    p.add_argument("--beam", type=int, default=5, help="beam size (1 = greedy)")
    p.add_argument("--len-penalty", type=float, default=1.0)
    p.add_argument("--threads", type=int, default=1, help="ORT intra-op threads")
    p.add_argument("--batch-size", type=int, default=None, help="segments per decoder call (default 1 ONNX, 16 torch)")
    p.add_argument("--no-split", action="store_true", help="do not split lines into sentences")
    p.add_argument("--native-digits", action="store_true", help="write the target script's digits, not ASCII")
    p.add_argument("--backend", choices=["auto", "onnx", "torch"], default="auto")
    p.add_argument("--output", "-o", default="-", help="output file ('-' = stdout)")
    p.add_argument("--stats", action="store_true", help="timing + config JSON on stderr")
    return p.parse_args(argv)


def main(argv=None, *, translator=None) -> int:
    a = parse_args(argv)
    try:
        check_direction(a.src, a.tgt)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.beam < 1 or a.threads < 1 or (a.batch_size is not None and a.batch_size < 1):
        print("error: --beam, --threads and --batch-size must be >= 1", file=sys.stderr)
        return 2
    for stream in (sys.stdin, sys.stdout):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    t0 = time.perf_counter()
    try:
        tr = translator or Translator.load(a.model, a.tokenizer, beam=a.beam, len_penalty=a.len_penalty,
                                           threads=a.threads, backend=a.backend, batch_size=a.batch_size,
                                           split=not a.no_split, native_digits=a.native_digits)
        src = sys.stdin.read() if a.input == "-" else open(a.input, encoding="utf-8").read()
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    t_load = time.perf_counter() - t0
    lines = src.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    t1 = time.perf_counter()
    out = tr.translate(lines, a.src, a.tgt) if lines else []
    t_tr = time.perf_counter() - t1
    text = "".join(o.replace("\n", " ") + "\n" for o in out)
    if a.output == "-":
        sys.stdout.write(text)
        sys.stdout.flush()
    else:
        with open(a.output, "w", encoding="utf-8") as f:
            f.write(text)
    if a.stats:
        print(json.dumps({"lines": len(lines), "load_s": round(t_load, 3), "translate_s": round(t_tr, 3),
                          "ms_per_line": round(1000 * t_tr / max(len(lines), 1), 1), **tr.describe()},
                         default=str), file=sys.stderr)
    return 0
