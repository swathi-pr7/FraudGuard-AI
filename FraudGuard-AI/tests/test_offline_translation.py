import json
import subprocess
from pathlib import Path
from unittest.mock import patch
import pytest
from core import offline_translation as ot

@pytest.mark.parametrize('lang,text', [('kn','ಹಣ ಕಳುಹಿಸಿ'),('hi','पैसे भेजें')])
def test_utf8_local_request(lang,text):
    with patch.object(ot,'is_available',return_value=True), patch.object(ot,'runtime_paths',return_value=(Path('python'),Path('model'))), patch.object(ot.subprocess,'run') as run:
        run.return_value.stdout=json.dumps({'translation':"Don't share your OTP."})
        assert ot.translate_message(text,lang,consent=True)=="Don't share your OTP."
        assert json.loads(run.call_args.kwargs['input'])=={'text':text,'source':lang}
        assert not run.call_args.kwargs['shell']
        assert text not in str(run.call_args.args)
        assert run.call_args.kwargs['timeout']==90

@pytest.mark.parametrize('text,lang,consent',[('hello','hi',False),('a','kn',True),('x'*501,'kn',True),('hello','xx',True)])
def test_invalid_request(text,lang,consent):
    with patch.object(ot.subprocess,'run') as run:
        with pytest.raises(ot.TranslationError): ot.translate_message(text,lang,consent=consent)
        run.assert_not_called()

def test_missing_model():
    with patch.object(ot,'is_available',return_value=False),patch.object(ot.subprocess,'run') as run:
        with pytest.raises(ot.TranslationError,match='configuration'): ot.translate_message('ಪಾವತಿ ಮಾಡಿ' if False else 'ಪಾವತಿ ಮಾಡಿ','kn',consent=True)
        run.assert_not_called()

@pytest.mark.parametrize('result',['bad-json','{}','{"translation":"हिन्दी"}','{"translation":"1234"}'])
def test_bad_output(result):
    with patch.object(ot,'is_available',return_value=True),patch.object(ot.subprocess,'run') as run:
        run.return_value.stdout=result
        with pytest.raises(ot.TranslationError): ot.translate_message('पैसे भेजें','hi',consent=True)

def test_timeout_sanitized():
    with patch.object(ot,'is_available',return_value=True),patch.object(ot.subprocess,'run',side_effect=subprocess.TimeoutExpired(['secret'],90)):
        with pytest.raises(ot.TranslationError,match='^service$'): ot.translate_message('पैसे भेजें','hi',consent=True)

def test_worker_roundtrip_with_fake_model(tmp_path):
    import sys
    model = tmp_path / 'model'
    package = model / 'code' / 'itm'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('', encoding='utf-8')
    (package / 'infer.py').write_text('''class Translator:
    @classmethod
    def load(cls, path):
        return cls()
    def translate(self, text, src, tgt):
        assert src == "kn" and tgt == "en" and text == "ಹಣ ಕಳುಹಿಸಿ"
        print("diagnostic log")
        return "Send money."
''', encoding='utf-8')
    with patch.object(ot,'runtime_paths',return_value=(Path(sys.executable),model)),patch.object(ot,'is_available',return_value=True):
        assert ot.translate_message('ಹಣ ಕಳುಹಿಸಿ','kn',consent=True)=='Send money.'
