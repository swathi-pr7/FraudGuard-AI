"""Eval harness: chrF++/BLEU per direction + comparison with IndicTrans2's published chrF++.

CLI: ``python -m itm.eval --help``. CPU only; scores the fp32 checkpoint (torch) or the int8/fp32 ONNX
export bundle (itm.export.runner) through one pipeline. Eval text never leaves the process (reports hold
scores and counts only).
"""
