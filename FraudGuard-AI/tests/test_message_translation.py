from unittest.mock import Mock, patch
import pytest
from core.message_translation import translate_message, TranslationError, ENDPOINT

@pytest.mark.parametrize('lang,text', [('kn','ಹಣ ಕಳುಹಿಸಿ'),('hi','पैसे भेजें')])
def test_success(lang,text):
    with patch('core.message_translation.requests.post') as post:
        post.return_value = Mock(status_code=200)
        post.return_value.json.return_value = {'data':{'translations':[{'translatedText':'Send money.'}]}}
        assert translate_message(text,lang,consent=True,api_key='fake') == 'Send money.'
        assert post.call_args.args == (ENDPOINT,)
        assert post.call_args.kwargs['json']['source']==lang
        assert post.call_args.kwargs['json']['q']==text
        assert not post.call_args.kwargs['allow_redirects']

@pytest.mark.parametrize('text,lang,consent,key', [('ಹಣ ಕಳುಹಿಸಿ','kn',False,'fake'),('ಹಣ ಕಳುಹಿಸಿ','kn',True,''),('x','hi',True,'fake'),('x'*3001,'hi',True,'fake'),('hello','xx',True,'fake')])
def test_reject_without_network(text,lang,consent,key):
    with patch('core.message_translation.requests.post') as post:
        with pytest.raises(TranslationError): translate_message(text,lang,consent=consent,api_key=key)
        post.assert_not_called()

@pytest.mark.parametrize('status,data', [(403,{}),(302,{}),(200,{}),(200,{'data':{'translations':[{'translatedText':'हिन्दी'}]}})])
def test_bad_result(status,data):
    with patch('core.message_translation.requests.post') as post:
        post.return_value=Mock(status_code=status)
        post.return_value.json.return_value=data
        with pytest.raises(TranslationError): translate_message('पैसे भेजें','hi',consent=True,api_key='fake')

def test_network_error_is_sanitized():
    import requests
    with patch('core.message_translation.requests.post', side_effect=requests.Timeout('secret-key')):
        with pytest.raises(TranslationError) as error: translate_message('ಪಾವತಿ ಮಾಡಿ','kn',consent=True,api_key='secret-key')
        assert 'secret-key' not in str(error.value)
