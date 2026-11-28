"""Local screenshot extraction. No network or persistent image files."""
import io
import os
import shutil
import subprocess
from pathlib import Path
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 12_000_000
MAX_TEXT = 10000
LANGUAGES = {'en': 'eng', 'kn': 'kan+eng', 'hi': 'hin+eng'}

class OCRError(ValueError):
    pass

def executable():
    configured = os.environ.get('FRAUDGUARD_TESSERACT')
    if configured:
        return configured if Path(configured).is_file() else None
    default = Path(r'C:\Program Files\Tesseract-OCR\tesseract.exe')
    return str(default) if default.is_file() else shutil.which('tesseract')

def extract_text(data, language='en'):
    if language not in LANGUAGES:
        raise OCRError('Unsupported language')
    if not isinstance(data, bytes) or not data or len(data) > MAX_BYTES:
        raise OCRError('Invalid image size')
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in ('PNG', 'JPEG') or im.width * im.height > MAX_PIXELS or getattr(im, 'n_frames', 1) != 1:
                raise OCRError('Unsupported image or dimensions')
            im = ImageOps.exif_transpose(im).convert('RGBA')
            background = Image.new('RGBA', im.size, 'white')
            background.alpha_composite(im)
            gray = ImageOps.autocontrast(background.convert('L'))
            if gray.resize((1, 1)).getpixel((0, 0)) < 100:
                gray = ImageOps.invert(gray)
            buffer = io.BytesIO()
            gray.save(buffer, format='PNG')
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise OCRError('Invalid image') from exc
    exe = executable()
    if not exe:
        raise OCRError('OCR is not installed')
    env = os.environ.copy()
    if not env.get('TESSDATA_PREFIX') and Path(r'D:\FraudGuard-OCR\tessdata').is_dir():
        env['TESSDATA_PREFIX'] = r'D:\FraudGuard-OCR\tessdata'
    try:
        result = subprocess.run([exe, 'stdin', 'stdout', '-l', LANGUAGES[language], '--psm', '6'], input=buffer.getvalue(), capture_output=True, timeout=30, env=env, check=True)
        text = result.stdout.decode('utf-8').strip()
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise OCRError('OCR failed or timed out') from exc
    if not text or len(text) > MAX_TEXT:
        raise OCRError('No readable text or text too long')
    return text
