import io
import subprocess
from types import SimpleNamespace
import pytest
from PIL import Image
from core import screenshot_ocr as ocr

@pytest.fixture
def png():
    b = io.BytesIO()
    Image.new('RGB', (100, 100), 'white').save(b, format='PNG')
    return b.getvalue()

@pytest.mark.parametrize('lang,expected', [('en','eng'), ('kn','kan+eng'), ('hi','hin+eng')])
def test_language_mapping(monkeypatch, png, lang, expected):
    monkeypatch.setattr(ocr, 'executable', lambda: 'fake-tesseract')
    def run(args, **kw):
        assert args == ['fake-tesseract','stdin','stdout','-l',expected,'--psm','6']
        assert kw['timeout'] == 30 and kw['check']
        assert kw['input'].startswith(b'\x89PNG')
        return SimpleNamespace(stdout='Review text'.encode())
    monkeypatch.setattr(ocr.subprocess, 'run', run)
    assert ocr.extract_text(png, lang) == 'Review text'

@pytest.mark.parametrize('data', [b'', b'not an image', b'x'*(ocr.MAX_BYTES+1)])
def test_invalid_data(data):
    with pytest.raises(ocr.OCRError):
        ocr.extract_text(data)

def test_invalid_language(png):
    with pytest.raises(ocr.OCRError):
        ocr.extract_text(png, 'other')

def test_pixel_limit(monkeypatch, png):
    monkeypatch.setattr(ocr, 'MAX_PIXELS', 9999)
    with pytest.raises(ocr.OCRError):
        ocr.extract_text(png)

def test_missing_engine(monkeypatch, png):
    monkeypatch.setattr(ocr, 'executable', lambda: None)
    with pytest.raises(ocr.OCRError):
        ocr.extract_text(png)

def test_timeout(monkeypatch, png):
    monkeypatch.setattr(ocr, 'executable', lambda: 'fake')
    def run(*args, **kwargs):
        raise subprocess.TimeoutExpired('fake', 30)
    monkeypatch.setattr(ocr.subprocess, 'run', run)
    with pytest.raises(ocr.OCRError):
        ocr.extract_text(png)

@pytest.mark.parametrize('out', [b'  ', b'x'*10001])
def test_invalid_output(monkeypatch, png, out):
    monkeypatch.setattr(ocr, 'executable', lambda: 'fake')
    monkeypatch.setattr(ocr.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=out))
    with pytest.raises(ocr.OCRError):
        ocr.extract_text(png)
