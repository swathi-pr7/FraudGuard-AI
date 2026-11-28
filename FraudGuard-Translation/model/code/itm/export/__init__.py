"""ONNX export, int8 PTQ, ORT runner and bench for the translation model.

Layout:
- ``quant``   numpy-only per-channel symmetric int8 weight quantisation (U8S8 full range, reduce_range).
- ``graphs``  hand-built ONNX graphs (``onnx.helper``, opset 17, default domain only): encoder (+cross
  K/V), one decoder-step graph per decoder side, sliced out-projection.
- ``bundle``  writes a bundle dir (graphs + host embedding table + slice ids + manifest).
- ``runner``  numpy + onnxruntime only (no torch, no onnx): host embedding, encoder, decoder steps,
  sliced out-projection, greedy / beam / teacher-forced decoding. Used by tests, eval and inference.
- ``timing``  numpy + onnxruntime only: latency bench and x64-vs-arm64 cosine check (Mac).
- ``bench``   builds the random-init bench graphs + fixed inputs + x64 reference logits (needs torch).

Import the submodules directly; this package imports nothing heavy.
"""
