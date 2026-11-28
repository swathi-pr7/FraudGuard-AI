import pytest
from security.url_checker import check_url, extract_links
from security.email_checker import check_email, sender_domain
from frontend.translations import ROWS, tr

@pytest.mark.parametrize('value', ['', 'javascript:alert(1)', 'file:///tmp/x', 'https://', 'https://example.com:99999', 'https://bad host.example', 'https://example.com\\bad', 'https://example.com\n/path', 'https://-bad.example'])
def test_invalid_url(value):
    assert not check_url(value)['valid']

@pytest.mark.parametrize('value,flag', [('http://example.com','url_http'),('https://192.0.2.10/path','url_ip'),('https://name@example.com','url_userinfo'),('https://bit.ly/demo','url_short'),('https://xn--bcher-kva.example','url_idn'),('https://example.com:8080','url_port'),('https://example.com/%20','url_encoded'),('example.com','url_scheme_unknown')])
def test_url_flags(value, flag):
    result = check_url(value)
    assert result['valid'] and flag in result['flags']
    assert result['decision'] == 'Manual Verification Required'
    assert all(all(tr(x,l) != x for l in ('en','kn','hi')) for x in result['flags'])


def test_clean_structure_not_safety_proof():
    assert check_url('https://example.com')['decision'] == 'Low Detected Risk'
    assert check_url('https://example.com')['flags'] == ()


def test_extract_links():
    assert extract_links('See https://example.com/path. Then www.example.org!') == ('https://example.com/path','www.example.org')


def low(text,source):
    assert source == 'SMS'
    return {'success': True, 'decision':'Low Detected Risk','category':'Legitimate','risk_score':1.0,'indicators':[],'raw':text}


def test_email_review_on_reply_mismatch():
    result = check_email('sender@example.com','Hello','Meeting tomorrow',low,'sender@example.org')
    assert result['decision'] == 'Manual Verification Required'
    assert 'email_reply_diff' in result['flags']
    assert 'raw' not in result['ml'] and 'sender' not in result


def test_email_ml_alert_preserved():
    def alert(text,source): return dict(low(text,source),decision='Potential Fraud',category='KYC Fraud')
    assert check_email('demo@example.com','Subject','Text',alert)['decision'] == 'Potential Fraud'


def test_email_link_review():
    result = check_email('demo@example.com','Subject','See http://192.0.2.10/test',low)
    assert result['decision'] == 'Manual Verification Required'
    assert {'url_http','url_ip'} <= set(result['flags'])


def test_email_unavailable_is_not_low_risk():
    def fail(*args,**kwargs): raise RuntimeError('offline')
    result = check_email('demo@example.com','Subject','Text',fail)
    assert result['decision'] == 'Manual Verification Required'
    assert 'email_ml_unavailable' in result['flags']


def test_email_missing_text():
    assert not check_email('demo@example.com','','',low)['valid']


def test_sender_address_validation():
    assert sender_domain('sender@example.com') == 'example.com'
    assert sender_domain('Sender <sender@example.com>') is None
    assert sender_domain('bad..name@example.com') is None
    assert sender_domain('sender@-example.com') is None


def test_translation_catalog():
    assert all(len(row)==3 and all(row) for row in ROWS.values())


@pytest.mark.parametrize('reply', ['', '   ', 'faculty@example.com'])
def test_email_optional_reply_no_false_warning(reply):
    result = check_email('faculty@example.com', 'Class schedule', 'Your class starts tomorrow.', low, reply)
    assert result['flags'] == ()
    assert result['decision'] == 'Low Detected Risk'


def test_email_supplied_invalid_reply_still_reviewed():
    result = check_email('faculty@example.com', 'Class schedule', 'Your class starts tomorrow.', low, 'not-an-address')
    assert 'email_reply_invalid' in result['flags']
    assert result['decision'] == 'Manual Verification Required'
