"""Run downloaded model code in a separate process. Not an OS security sandbox."""
import contextlib
import json
from pathlib import Path
import sys


def main():
    if len(sys.argv) != 2:
        raise ValueError('model path required')
    model = Path(sys.argv[1]).resolve()
    data = json.loads(sys.stdin.buffer.read(16000).decode('utf-8'))
    source, text = data['source'], data['text']
    if source not in ('kn', 'hi') or not isinstance(text, str) or not 3 <= len(text.strip()) <= 500 or len(text) > 500:
        raise ValueError('invalid request')
    sys.path.insert(0, str(model / 'code'))
    # Keep model logging away from the JSON response.
    with contextlib.redirect_stdout(sys.stderr):
        from itm.infer import Translator
        translator = Translator.load(str(model))
        translated = translator.translate(text, src=source, tgt='en')
    if not isinstance(translated, str):
        raise ValueError('invalid result')
    print(json.dumps({'translation': translated}, ensure_ascii=True))

if __name__ == '__main__':
    try:
        main()
    except Exception:
        sys.exit(1)
