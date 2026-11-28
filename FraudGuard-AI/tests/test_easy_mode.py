from pathlib import Path
from frontend.translations import ROWS, tr
from frontend.easy_mode import unsupported_script, safety_actions

ROOT = Path(__file__).resolve().parent.parent

def test_translation_catalog():
    for key, values in ROWS.items():
        assert len(values) == 3 and all(values)
        assert [tr(key, lang) for lang in ('en','kn','hi')] == list(values)

def test_script_guard():
    assert not unsupported_script('Pay ₹500?')
    assert unsupported_script('ಹಣ ಕಳುಹಿಸಿ')
    assert unsupported_script('पैसे भेजें')

def test_safety_actions():
    assert 'stop_pay' in safety_actions('Unknown', 'Manual Verification Required')
    assert 'stop_pay' not in safety_actions('Legitimate', 'Low Detected Risk')
    assert 'pin' in safety_actions('Unknown', 'Manual Verification Required', True)

def test_simple_home_and_language():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT/'app.py'), default_timeout=60).run()
    assert not at.exception
    assert at.radio(key='dashboard_view').value == 'Simple'
    at.selectbox(key='easy_language').set_value('kn').run()
    assert not at.exception
    assert any(tr('tagline','kn') == item.value for item in at.header)
    at.selectbox(key='easy_language').set_value('hi').run()
    assert not at.exception
    assert any(tr('tagline','hi') == item.value for item in at.header)

def test_message_guard_and_demo():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT/'app.py'), default_timeout=60).run()
    at.radio(key='easy_nav').set_value('message').run()
    at.text_area(key='easy_message').set_value('ಹಣ ಕಳುಹಿಸಿ')
    next(b for b in at.button if b.label == tr('check')).click().run()
    assert not at.exception
    assert any(tr('unsupported') in w.value for w in at.warning)
    assert 'last_analysis' not in at.session_state
    at.button(key='easy_fill').click().run()
    next(b for b in at.button if b.label == tr('check')).click().run()
    assert not at.exception
    assert at.session_state['last_analysis']['decision'] == 'Potential Fraud'
