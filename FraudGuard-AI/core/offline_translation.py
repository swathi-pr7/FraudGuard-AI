"""Optional local translation via a separate, explicitly configured Python runtime."""
import json
import os
from pathlib import Path
import subprocess
import unicodedata

MAX_TEXT = 500
MAX_OUTPUT = 3000
LANGUAGES = frozenset(('kn', 'hi'))

class TranslationError(Exception):
    """Sanitized error; never return input, filesystem paths or subprocess logs."""


def runtime_paths():
    root = Path(os.environ.get('FRAUDGUARD_TRANSLATION_HOME') or
                Path(__file__).resolve().parents[2] / 'FraudGuard-Translation')
    python = root / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    return python, root / 'model'


def is_available():
    python, model = runtime_paths()
    return python.is_file() and all((model / name).exists() for name in (
        'code/itm/infer/__init__.py', 'encoder.onnx', 'decoder_side0.onnx',
        'decoder_side1.onnx', 'outproj.onnx', 'tokenizer', 'manifest.json',
        'embed_q.npy', 'embed_scale.npy', 'slice_ids.npy'))


def translate_message(text, source, *, consent=False):
    if consent is not True:
        raise TranslationError('consent')
    if source not in LANGUAGES or not isinstance(text, str) or not 3 <= len(text.strip()) <= MAX_TEXT or len(text) > MAX_TEXT:
        raise TranslationError('input')
    if not is_available():
        raise TranslationError('configuration')
    python, model = runtime_paths()
    try:
        result = subprocess.run([str(python), '-I', str(Path(__file__).with_name('offline_translation_worker.py').resolve()), str(model.resolve())],
            input=json.dumps({'text': text.strip(), 'source': source}, ensure_ascii=True),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8', errors='strict',
            timeout=90, check=True, shell=False)
        translated = json.loads(result.stdout)['translation']
        if not isinstance(translated, str) or not 3 <= len(translated.strip()) <= MAX_OUTPUT:
            raise TranslationError('result')
        if not any(c.isalpha() for c in translated) or any(c.isalpha() and 'LATIN' not in unicodedata.name(c, '') for c in unicodedata.normalize('NFKC', translated)):
            raise TranslationError('result')
        return translated.strip()
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError):
        raise TranslationError('service') from None
