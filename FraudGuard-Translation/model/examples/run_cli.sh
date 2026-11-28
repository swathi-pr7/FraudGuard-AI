#!/usr/bin/env bash
# Command-line examples. Run from the root of a clone of this model repo.
set -euo pipefail
pip install -r code/requirements.txt

# int8 bundle (repo root): English -> Hindi, one sentence per line (stdin or a file argument)
echo "The weather is nice today." | PYTHONPATH=code python -m itm.infer --model . --src en --tgt hi

# fp32 bundle (fp32/): Hindi -> English; the tokenizer is found in ../tokenizer
echo "मुझे कल सुबह दिल्ली जाना है।" | PYTHONPATH=code python -m itm.infer --model fp32 --src hi --tgt en

# greedy decoding (faster) and timing stats on stderr
echo "Where is the railway station?" | PYTHONPATH=code python -m itm.infer --model . --src en --tgt ta --beam 1 --stats
