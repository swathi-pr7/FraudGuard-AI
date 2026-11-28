"""Translate a few sentences with the int8 bundle (repo root) or the fp32 bundle (fp32/).

Run from the root of a clone of this model repo:
    pip install -r code/requirements.txt
    python examples/translate.py                 # int8 (default, 60 MB)
    python examples/translate.py --variant fp32  # fp32 ONNX (238 MB, same model before quantisation)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from itm.infer import Translator  # noqa: E402

EXAMPLES = [
    ("en", "hi", "The weather is nice today."),
    ("en", "ta", "Where is the railway station?"),
    ("en", "bn", "Please send me the report by tomorrow."),
    ("hi", "en", "मुझे कल सुबह दिल्ली जाना है।"),
    ("ta", "en", "இன்று மழை பெய்யும் என்று நினைக்கிறேன்."),
    ("bn", "en", "আমি প্রতিদিন সকালে বই পড়ি।"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["int8", "fp32"], default="int8")
    ap.add_argument("--beam", type=int, default=5, help="beam size (1 = greedy)")
    a = ap.parse_args()
    model_dir = ROOT if a.variant == "int8" else ROOT / "fp32"
    tr = Translator.load(model_dir, ROOT / "tokenizer", beam=a.beam, threads=1)
    for src, tgt, text in EXAMPLES:
        print(f"[{a.variant}] {src}->{tgt}: {text}\n    -> {tr.translate(text, src=src, tgt=tgt)}")


if __name__ == "__main__":
    main()
