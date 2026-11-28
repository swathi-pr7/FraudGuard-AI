---
license: other
license_name: upstream-data-licences
license_link: LICENSE
library_name: onnx
pipeline_tag: translation
language:
- en
- hi
- ta
- bn
- te
- ml
- gu
- pa
- kn
- mr
- as
- or
tags:
- translation
- indic
- onnx
- int8
- machine-translation
---

# indic-translate-mini

A small, fast translation model for **English <-> Indic languages**. One model covers 11 Indian languages, to and
from English (22 directions):

| Language | Code | Script |
|---|---|---|
| Hindi | `hi` | Devanagari |
| Bengali | `bn` | Bengali |
| Tamil | `ta` | Tamil |
| Telugu | `te` | Telugu |
| Marathi | `mr` | Devanagari |
| Gujarati | `gu` | Gujarati |
| Kannada | `kn` | Kannada |
| Malayalam | `ml` | Malayalam |
| Punjabi | `pa` | Gurmukhi |
| Odia | `or` | Odia |
| Assamese | `as` | Bengali-Assamese |

Output is in the native script of the target language.

> **Best for short, everyday sentences.** For whole documents and long or complex text, use the earlier
> [en-indic-translate-v1 collection](https://huggingface.co/collections/sulabhkatiyar/en-indic-translate-v1). Try this
> model in your browser: [indic-translate-mini Space](https://huggingface.co/spaces/sulabhkatiyar/indic-translate-mini).

## What it offers

- **10-19x faster than IndicTrans2-distilled (IT2-distilled, 200M) and 42-71x faster than IndicTrans2 (IT2, 1B)**,
  AI4Bharat's English <-> Indic models. Time per sentence on the same x86 CPU (1 thread; greedy shown, beam 5 in
  [details](#speed-and-memory-vs-indictrans2-same-cpu)):

  | Direction | This model (int8) | IT2-distilled | IT2 |
  |---|---|---|---|
  | En -> Indic (ms) | 120-125 | 2,300 | 8,200 |
  | Indic -> En (ms) | 150 | 1,660 | 6,320 |

- **Fast on a plain CPU** (int8, 1 thread, [Speed](#speed)):
  - Apple M1: **25 ms** per short sentence, **70 ms** with beam 5.
  - x86 server CPU: **120-150 ms** per sentence (greedy).
- **Low memory**: **160-170 MB** peak RAM; loads in **0.3-0.4 s**.
- **Small**: **48.8M parameters**; **60 MB** int8 download (fp32: 238 MB).
- **One model for all 22 directions**:
  - 11 languages, to and from English, chosen by a target-language tag.
  - IndicTrans2 uses separate English -> Indic and Indic -> English models
    ([releases](https://github.com/AI4Bharat/IndicTrans2#multilingual-translation-models)).
  - 8x fewer parameters than the two IndicTrans2-distilled models, 44x fewer than the two IndicTrans2 1B models.
- **Built for edge and on-device use**: runs offline on CPU with `numpy`, `onnxruntime` and `sentencepiece`; no
  PyTorch, no GPU.
- **English -> Odia beats IndicTrans2 (1.1B)** on FLORES-200, IN22-Gen and IN22-Conv ([Evaluation](#evaluation)).

## Intended use

Fast, offline, sentence-level translation between English and the 11 Indian languages above, in apps, on edge devices
and on servers without a GPU. Also a compact baseline for Indian-language translation research.

## How to run

Files:
- Root (default, int8): ONNX encoder, decoders and output layer, embedding table, `manifest.json`.
- `fp32/`: the same bundle, unquantised.
- `tokenizer/`: SentencePiece model, shared by both bundles.
- `code/`: inference package and `requirements.txt`.
- `examples/`: `translate.py` (Python) and `run_cli.sh` (command line).

Needs `numpy`, `onnxruntime` and `sentencepiece` (no PyTorch). From a clone of this repo:

```bash
pip install -r code/requirements.txt

# int8 bundle (repo root), English -> Hindi; one sentence per line, from a file or stdin
echo "The weather is nice today." | PYTHONPATH=code python -m itm.infer --model . --src en --tgt hi
# -> आज मौसम अच्छा है।

# fp32 bundle (fp32/), Hindi -> English
echo "मुझे कल सुबह दिल्ली जाना है।" | PYTHONPATH=code python -m itm.infer --model fp32 --src hi --tgt en
# -> I have to go to Delhi tomorrow morning.
```

```python
import sys; sys.path.insert(0, "code")
from itm.infer import Translator

tr = Translator.load(".")                       # int8 bundle; tokenizer from ./tokenizer
# tr = Translator.load("fp32", "tokenizer")     # fp32 bundle
print(tr.translate("Where is the railway station?", src="en", tgt="ta"))   # ரயில் நிலையம் எங்கே?
print(tr.translate(["Please send me the report by tomorrow."], src="en", tgt="bn"))
# ['অনুগ্রহ করে আমাকে আগামীকালের রিপোর্ট পাঠান।']
print(tr.translate("আমি প্রতিদিন সকালে বই পড়ি।", src="bn", tgt="en"))   # I read books every morning.
```

`python examples/translate.py [--variant fp32]` prints six examples; int8 and fp32 give identical output on them.
The outputs above are real outputs of this release (beam 5).

Language codes: `en hi ta bn te ml gu pa kn mr as or`. Default decoding: beam 5, length penalty 1.0 (`--beam 1` for
greedy). Input is split into sentences and translated one by one; line breaks are kept. `--native-digits` writes the
target script's digits.

## Model details

- Encoder-decoder transformer: d_model 512, 10 encoder / 2 decoder layers, SwiGLU feed-forward, rotary positions,
  grouped-query attention in the decoder.
- A shared 16k SentencePiece vocabulary with one output mask per target language.
- 48.8M parameters, trained from scratch. `config.json` lists the dimensions, languages and shipped files.

## Training data

About 101M de-duplicated sentence pairs, used in both directions (about 213M training examples, including
multi-sentence and document-level examples), from the sources below. Each source keeps its own licence (as stated by
the source) and terms, which users must follow.

| Source | Content used | Licence (as stated by the source) |
|---|---|---|
| [BPCC](https://huggingface.co/datasets/ai4bharat/BPCC) (AI4Bharat), mined: comparable, NLLB-filtered, Samanantar-filtered, Samanantar++ | parallel sentences | CC0 packaging; AI4Bharat does not own the underlying text and original-source terms apply. Upstream corpora inside include Samanantar (whose components include IITB English-Hindi, CC-BY-NC-4.0; PMIndia, CC-BY-4.0; WikiMatrix, CC-BY-SA) and NLLB-derived bitext (ODC-BY plus the terms of the original sources) |
| BPCC, existing seed: ILCI, MASSIVE | parallel sentences | CC0 packaging; original-source terms apply (MASSIVE: CC-BY-4.0) |
| BPCC-H-Wiki, BPCC-H-Daily, BPCC-Seed | human-translated sentences | CC-BY-4.0 |
| [Pralekha](https://huggingface.co/datasets/ai4bharat/Pralekha) (AI4Bharat), train split | parallel documents | CC-BY-4.0 |
| [Shiksha](https://huggingface.co/datasets/SPRINGLab/shiksha) (SPRING Lab, IIT Madras), train split, English-source pairs | parallel sentences | CC-BY-4.0 |
| [OPUS](https://opus.nlpl.eu) wikimedia | parallel sentences | CC-BY-SA-4.0 |
| OPUS translatewiki | parallel UI strings | CC-BY-3.0 |
| OPUS GNOME | parallel UI strings | same licence as the original GNOME sources (per OPUS) |
| OPUS Tatoeba | parallel sentences | CC-BY-2.0-FR |
| Synthetic number / URL / placeholder pairs | short parallel pairs | -- |
| Synthetic Indic -> English pairs (about 1.2M) | Indic sentences of the corpora above, paired with English | terms of those corpora apply |

OPUS: J. Tiedemann, 2012, *Parallel Data, Tools and Interfaces in OPUS*, LREC 2012. Every training sentence that
overlaps an evaluation set (FLORES-200, IN22-Gen, IN22-Conv, WMT24++, NTREX) was removed before training.

## Training

- About 5.9B training tokens (source + target), drawn from the data above.
- About 45k updates with batches of about 131k tokens.
- Optimizer: AdamW, peak learning rate 1e-3, label smoothing 0.1, mixed precision.

## Evaluation

chrF++ (sacreBLEU 2.5.1, word order 2, IndicNLP tokenisation for Indic text, as in IndicTrans2) on FLORES-200 devtest,
IN22-Gen, IN22-Conv and WMT24++ (9 languages, English -> Indic). **fp32 weights, beam 5 (length penalty 1.0), raw
references**: the setting of the published IndicTrans2 1.1B results (Gala et al. 2023, TMLR Tables 12-14), whose
numbers are copied from the paper. Beam 5 scores 0.7 to 1.1 chrF++ above greedy. FLORES-200 dev was used only for
checkpoint selection.

### Averages over the 11 languages

| Set | Direction | This model | IndicTrans2 | Difference | BLEU |
|---|---|---|---|---|---|
| FLORES-200 devtest | English -> Indic | 50.2 | 54.3 | -4.1 | 19.9 |
| FLORES-200 devtest | Indic -> English | 54.6 | 63.9 | -9.3 | 28.5 |
| IN22-Gen | English -> Indic | 47.4 | 50.8 | -3.4 | 18.6 |
| IN22-Gen | Indic -> English | 54.6 | 64.3 | -9.7 | 29.3 |
| IN22-Conv | English -> Indic | 43.8 | 46.4 | -2.6 | 16.6 |
| IN22-Conv | Indic -> English | 51.6 | 56.9 | -5.2 | 28.8 |
| WMT24++ (9 languages) | English -> Indic | 43.9 | n/a | n/a | 15.6 |

### Per direction, chrF++ (difference to IndicTrans2 in brackets)

| Direction | FLORES devtest | IN22-Gen | IN22-Conv | WMT24++ |
|---|---|---|---|---|
| en-as | 41.8 (-1.5) | 43.5 (-3.6) | 44.7 (-2.1) | -- |
| en-bn | 48.9 (-5.4) | 47.3 (-4.5) | 46.3 (-3.4) | 40.7 |
| en-gu | 52.2 (-3.8) | 49.4 (-4.1) | 48.9 (-4.2) | 46.0 |
| en-hi | 54.8 (-4.8) | 52.0 (-4.7) | 46.7 (-2.9) | 34.2 (see [Limitations](#limitations)) |
| en-kn | 51.2 (-4.9) | 48.7 (-2.3) | 32.2 (-1.6) | 50.0 |
| en-ml | 50.1 (-7.2) | 46.5 (-4.4) | 42.3 (-3.4) | 44.0 |
| en-mr | 46.8 (-4.5) | 44.6 (-6.4) | 44.0 (-4.6) | 42.8 |
| en-or | 50.6 (+1.4) | 46.4 (+2.5) | 42.0 (+1.8) | -- |
| en-pa | 51.1 (-2.4) | 48.7 (-1.9) | 55.1 (-2.7) | 51.7 |
| en-ta | 51.1 (-6.1) | 45.7 (-3.8) | 37.2 (-1.9) | 42.7 |
| en-te | 53.5 (-5.9) | 48.0 (-4.4) | 42.0 (-3.5) | 42.7 |
| as-en | 49.5 (-7.4) | 56.7 (-9.1) | 56.6 (-6.3) | -- |
| bn-en | 53.5 (-8.9) | 53.5 (-9.7) | 53.0 (-5.4) | -- |
| gu-en | 57.4 (-9.6) | 57.6 (-8.9) | 56.1 (-5.9) | -- |
| hi-en | 58.6 (-8.9) | 56.1 (-9.3) | 55.1 (-5.0) | -- |
| kn-en | 52.6 (-8.8) | 54.8 (-9.4) | 43.5 (-4.0) | -- |
| ml-en | 54.5 (-9.8) | 53.3 (-11.2) | 48.4 (-5.9) | -- |
| mr-en | 54.7 (-9.6) | 54.5 (-9.2) | 53.3 (-5.2) | -- |
| or-en | 55.0 (-9.9) | 57.4 (-8.8) | 55.4 (-5.0) | -- |
| pa-en | 57.0 (-9.4) | 53.5 (-9.9) | 56.5 (-6.2) | -- |
| ta-en | 50.9 (-10.4) | 49.3 (-10.5) | 42.0 (-3.8) | -- |
| te-en | 56.1 (-10.0) | 53.7 (-11.1) | 47.8 (-5.1) | -- |

WMT24++ has no IndicTrans2 column.

### int8 bundle vs fp32

Change in chrF++ of the int8 bundle against the fp32 ONNX bundle of the same model (greedy decoding, same CPU, full test sets):

| Set | English -> Indic | Indic -> English |
|---|---|---|
| FLORES-200 devtest | -0.22 | -0.28 |
| IN22-Gen | -0.17 | -0.33 |
| IN22-Conv | -0.11 | -0.20 |
| WMT24++ | -0.20 | -- |

Mean over all 75 direction x set pairs: **-0.22 chrF++**; the largest single change is WMT24++ English -> Tamil (-0.67).
The fp32 ONNX bundle gives the same scores as the PyTorch fp32 model.

### Speed

Mean wall-clock time per sentence, in **milliseconds (ms)**, batch 1 (one sentence at a time), onnxruntime 1.32.

| Device | Threads | Decoding, input | int8 (ms) | fp32 ONNX (ms) |
|---|---|---|---|---|
| Apple M1 | 1 | greedy, short / long sentence (18 / 63 source tokens) | 24-25 / 74-77 | -- |
| Apple M1 | 1 | beam 5, short / long sentence | 65-75 / 202-295 | -- |
| Apple M1 | 4 | beam 5, short / long sentence | 120-129 / 367-414 | -- |
| x86 server CPU, 4 vCPU, no VNNI | 1 | greedy, FLORES-200 devtest Hindi / Tamil, 100 sentences per direction | 121-151 | 339-382 |

In an earlier session on the same x86 CPU type, the PyTorch fp32 model took 409-436 ms per sentence. At batch 1,
1 thread is faster than 4 threads on the M1, so 1 thread is the default.

### Speed and memory vs IndicTrans2 (same CPU)

Intel Xeon 2.20 GHz (4 vCPU, AVX2, no VNNI), 1 thread, batch 1, first 100 FLORES-200 devtest sentences per direction;
all systems in one table row ran in the same session. **Mean end-to-end ms per sentence**, including pre- and
post-processing. IndicTrans2: the released `ai4bharat/indictrans2-{en-indic,indic-en}-dist-200M` and `-1B` models
(PyTorch 2.11 fp32, transformers 4.46.3, IndicTransToolkit, `max_length` 256, KV cache on).

| Direction | Decoding | This model, int8 (ms) | This model, fp32 ONNX (ms) | IndicTrans2-dist-200M, fp32 (ms) | IndicTrans2-1B, fp32 (ms) | Speed-up vs 200M, int8 (x) | Speed-up vs 1B, int8 (x) |
|---|---|---|---|---|---|---|---|
| en-hi | greedy | 121 | 339 | 2,298 | 8,232 | 19.0 | 67.9 |
| en-ta | greedy | 125 | 355 | 2,350 | 8,173 | 18.8 | 65.3 |
| hi-en | greedy | 149 | 382 | 1,672 | 6,271 | 11.3 | 42.2 |
| ta-en | greedy | 151 | 371 | 1,649 | 6,372 | 10.9 | 42.2 |
| en-hi | beam 5 | 323 | 524 | 5,584 | 21,498 | 17.3 | 66.6 |
| en-ta | beam 5 | 316 | 598 | 5,561 | 22,405 | 17.6 | 70.9 |
| hi-en | beam 5 | 284 | 521 | 2,941 | 13,250 | 10.3 | 46.6 |
| ta-en | beam 5 | 291 | 494 | 2,940 | 13,885 | 10.1 | 47.7 |

At the same fp32 precision this model is 4.4 to 10.7x faster than IndicTrans2-dist-200M and 16 to 41x faster than
IndicTrans2-1B.

Size, load time and peak process memory (RSS) in the same runs:

| System | Parameters | Load time (s) | Peak memory (GB) |
|---|---|---|---|
| This model, int8 | 48.8M (one model, all directions) | 0.3-0.4 | 0.16-0.17 |
| This model, fp32 ONNX | 48.8M (one model, all directions) | 0.9-1.1 | 0.35-0.36 |
| IndicTrans2-dist-200M, fp32 | 211.8M per model (one model per direction) | 4.4-13.8 | 1.9-2.1 |
| IndicTrans2-1B, fp32 | 1,116M (en-indic) / 1,023M (indic-en) | 3.2-7.0 | 4.8-6.1 |

Load time: from local disk, after Python imports.

## Limitations

- **English -> Hindi on WMT24++ (34.2) is low mainly because of the reference style.** The references end sentences
  with a Latin full stop (2,559 against 6 danda) where the model writes the danda; mapping the danda to "." alone adds
  1.5 chrF++. The references are also heavy post-edits (917 of 960) in colloquial Hindi, while the model's Hindi is
  more formal. The other WMT24++ directions score 41 to 52.
- **Quality is below IndicTrans2 (1.1B parameters)**: 2.6 to 4.1 chrF++ behind from English; into English 9 to 10
  behind on FLORES and IN22-Gen, 4 to 6 on IN22-Conv.
- Sentence-level only; long inputs are split into sentences.
- English <-> 11 Indian languages only; no Indic <-> Indic.
- Assamese and Odia have much less training data than the other languages.
- Automatic metrics only (chrF++, BLEU); no human evaluation or COMET.
- The web-mined training data may contain errors, bias and unsafe content; check numbers and named entities.

## Future work

- Better Indic -> English quality.
- More Indian languages.
- Measured speed and memory on phones and other on-device hardware.
- Broader domain coverage (for example conversational and technical text).

## Licence

Model weights and tokenizer: released openly; the terms of the training-data sources apply (see "Training data" and
`LICENSE`). Code (`code/`) and examples (`examples/`): Apache License 2.0 (in `LICENSE`).

## Citation and credits

If you use this model, please cite it:

```bibtex
@misc{indic_translate_mini_2026,
  title={indic-translate-mini: a small English <-> Indic translation model},
  author={Sulabh Katiyar},
  year={2026},
  howpublished={\url{https://huggingface.co/sulabhkatiyar/indic-translate-mini}}
}
```

The evaluation protocol, benchmarks and the comparison model come from the IndicTrans2 project:

```bibtex
@article{gala2023indictrans,
  title={IndicTrans2: Towards High-Quality and Accessible Machine Translation Models for all 22 Scheduled Indian Languages},
  author={Jay Gala and Pranjal A Chitale and A K Raghavan and Varun Gumma and Sumanth Doddapaneni and Aswanth Kumar M and Janki Atul Nawale and Anupama Sujatha and Ratish Puduppully and Vivek Raghavan and Pratyush Kumar and Mitesh M Khapra and Raj Dabre and Anoop Kunchukuttan},
  journal={Transactions on Machine Learning Research},
  year={2023},
  url={https://openreview.net/forum?id=vfT4YuzAYA}
}
```

FLORES-200 and OPUS:

```bibtex
@article{nllb2022,
  title={No Language Left Behind: Scaling Human-Centered Machine Translation},
  author={{NLLB Team} and Costa-juss{\`a}, Marta R. and others},
  journal={arXiv preprint arXiv:2207.04672},
  year={2022}
}

@inproceedings{tiedemann2012opus,
  title={Parallel Data, Tools and Interfaces in OPUS},
  author={Tiedemann, J{\"o}rg},
  booktitle={Proceedings of the Eighth International Conference on Language Resources and Evaluation (LREC 2012)},
  year={2012}
}
```

Training data is credited to AI4Bharat (BPCC, Pralekha), SPRING Lab IIT Madras (Shiksha), OPUS and the original
corpora listed in the table above. Evaluation sets: FLORES-200 (Meta / NLLB team), IN22 (AI4Bharat), WMT24++ (Google).
