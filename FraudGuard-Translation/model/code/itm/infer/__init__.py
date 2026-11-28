"""Inference package: English <-> 11 Indic languages over the int8 / fp32 ONNX export bundle.

Dependencies: numpy, onnxruntime, sentencepiece (torch only for the optional fp32 checkpoint backend).
Python API::

    from itm.infer import Translator
    tr = Translator.load("itm-int8")            # bundle dir; tokenizer from itm-int8/tokenizer
    tr.translate("How are you?", src="en", tgt="hi")

CLI: ``python -m itm.infer --model DIR --src en --tgt hi [--beam 5] [--threads 1] [FILE]`` (stdin by default).
Decoding: beam 5, length penalty 1.0 (fairseq rules, = ``ITMModel.beam_decode``); ``--beam 1`` = greedy.
"""
from __future__ import annotations

from .engine import LANGS, Translator, check_direction

__all__ = ["LANGS", "Translator", "check_direction"]
