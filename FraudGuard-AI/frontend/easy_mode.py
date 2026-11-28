"""Public-facing UI over the existing, unchanged Unified V4 backend."""
import unicodedata
import streamlit as st
from frontend.translations import tr, LANGUAGES, ROWS
from frontend.session_manager import clear_assessment, save_assessment, get_saved_assessment
from core.application_detector import analyze_application
from security.upi_checker import analyze_upi_payment
from security.reporting import get_reporting_guidance, generate_incident_report

PAGES = ('home', 'message', 'payment', 'url', 'email', 'help')
DECISIONS = ('Potential Fraud', 'Manual Verification Required', 'Low Detected Risk', 'Insufficient Information')
CATEGORY_ACTION = {'Digital Arrest': 'police', 'KYC Fraud': 'bank', 'Courier Fraud': 'parcel', 'UPI Fraud': 'pin'}


def unsupported_script(text):
    """Reject letters from non-Latin scripts, not a language detector."""
    return any(c.isalpha() and 'LATIN' not in unicodedata.name(c, '') for c in unicodedata.normalize('NFKC', text))


def safety_actions(category, decision, payment=False):
    keys = ['verify']
    if decision != 'Low Detected Risk':
        keys.insert(0, 'stop_pay')
    if category in CATEGORY_ACTION:
        keys.append(CATEGORY_ACTION[category])
    if payment and 'pin' not in keys:
        keys.append('pin')
    return keys


def emergency(t):
    st.warning(t('lost'))
    st.link_button(t('portal'), 'https://cybercrime.gov.in/', use_container_width=True)


def display_result(result, t, payment=False):
    st.divider()
    st.subheader(t('result'))
    decision = result.get('decision')
    if decision not in DECISIONS:
        decision = 'Insufficient Information'
    message = (result.get('message_analysis') or {}) if payment else result
    category = message.get('category') or 'Unknown'
    if decision == 'Potential Fraud':
        st.error(t(decision), icon='⚠️')
    elif decision == 'Low Detected Risk':
        st.info(t(decision))  # not a green safety guarantee
    else:
        st.warning(t(decision))
    st.write(t('category') + ': **' + t(category) + '**')
    st.caption(t('not_safe'))
    if payment:
        st.caption(t('address_note'))
    st.subheader(t('actions'))
    for key in safety_actions(category, decision, payment):
        st.write('• ' + t(key))
    st.write('• ' + t('private'))
    indicators = message.get('indicators') or []
    st.subheader(t('why'))
    if indicators:
        for item in indicators:
            key = item.get('indicator')
            aliases = {'upi_collect_risk': 'upi_collect', 'authority_impersonation': 'authority_claim', 'account_restriction': 'account_threat'}
            key = aliases.get(key, key)
            st.write('• ' + t(key if key in ROWS else 'other_sign'))
    elif not payment:
        st.caption(t('none'))
    if payment:
        if result.get('payment_type') == 'Collect Request':
            st.write('• ' + t('collect_warning'))
        if not message:
            st.caption(t('no_payment_text'))
    with st.expander(t('technical')):
        score = result.get('risk_score')
        st.metric(t('score'), f'{score:.2f}/100' if score is not None else 'N/A')
        for detail in [message.get('decision_reason'), *(result.get('findings') or []), *(result.get('recommendations') or [])]:
            if detail:
                st.write(detail)
        if result.get('disclaimer'):
            st.caption(result['disclaimer'])
    emergency(t)


def fill_message():
    st.session_state['easy_message'] = 'Transfer money immediately to avoid arrest.'


def message_page(t):
    st.title(t('message'))
    st.write(t('message_desc'))
    st.caption(t('trans_message_note'))
    st.caption(t('private'))
    from frontend.screenshot_panel import show_screenshot_panel
    show_screenshot_panel(t, clear_assessment)
    from frontend.translation_panel import show_translation_panel
    show_translation_panel(t, clear_assessment)
    source = st.selectbox(t('source'), ['WhatsApp', 'SMS', 'Call'], format_func=t, key='easy_source')
    st.button(t('example'), key='easy_fill', on_click=fill_message)
    with st.form('easy_message_form'):
        text = st.text_area(t('input'), height=160, max_chars=10000, key='easy_message')
        submit = st.form_submit_button(t('check'), type='primary', use_container_width=True)
    if submit:
        clear_assessment()
        if not text.strip():
            st.error(t('empty')); return
        if unsupported_script(text):
            st.warning(t('unsupported')); return
        try:
            result = analyze_application(text, source=source)
            if not result.get('success'):
                st.error(t('error')); return
            save_assessment(result, source)
        except Exception:
            st.error(t('error')); return
    saved = get_saved_assessment(source)
    if saved:
        display_result(saved, t)


def fill_payment():
    st.session_state.update(easy_upi='demo@sample', easy_amount=500.0, easy_type='Receive Money', easy_payment_message='Enter your UPI PIN to receive cashback.')


def payment_page(t):
    st.title(t('payment'))
    st.write(t('upi_desc'))
    st.caption(t('private'))
    st.caption(t('english_only'))
    st.button(t('example'), key='easy_fill_upi', on_click=fill_payment)
    with st.form('easy_upi_form'):
        upi = st.text_input(t('upi_id'), key='easy_upi', max_chars=255, placeholder='example@provider')
        amount = st.number_input(t('amount'), min_value=0.0, step=1.0, format='%.2f', key='easy_amount')
        kind = st.selectbox(t('type'), ['Send Money', 'Receive Money', 'Collect Request'], format_func=t, key='easy_type')
        message = st.text_area(t('optional'), key='easy_payment_message', max_chars=10000)
        submit = st.form_submit_button(t('check'), type='primary', use_container_width=True)
    if submit:
        clear_assessment()
        if unsupported_script(message):
            st.warning(t('unsupported')); return
        try:
            result = analyze_upi_payment(upi, amount, kind, message)
            if not result.get('success'):
                st.error(t('error'))
                with st.expander(t('technical')):
                    st.write(result.get('error', ''))
                return
            save_assessment(result, 'UPI')
        except Exception:
            st.error(t('error')); return
    saved = get_saved_assessment('UPI')
    if saved:
        display_result(saved, t, payment=True)


def report_page(t):
    st.title(t('help'))
    emergency(t)
    st.caption(t('dont_delay'))
    st.caption(t('report_note'))
    analysis = st.session_state.get('last_analysis')
    if not analysis:
        st.info(t('no_latest')); return
    st.subheader(t('latest'))
    decision = analysis.get('decision') or 'Insufficient Information'
    st.write(t(decision))
    selection = st.session_state.get('report_selection', {})
    # Same canonical keys as the V4 report page; selection persists on navigation.
    if 'report_money_lost' not in st.session_state:
        st.session_state['report_money_lost'] = selection.get('money_lost', 'No')
    lost = st.radio(t('money_lost'), ['No','Yes'], format_func=t, key='report_money_lost', horizontal=True) == 'Yes'
    guidance = get_reporting_guidance(analysis.get('category') or 'Unknown', lost)
    st.subheader(t('evidence'))
    available = []
    for i, item in enumerate(guidance['evidence_checklist']):
        key = f'evidence_{i}'
        if key not in st.session_state:
            st.session_state[key] = item in selection.get('evidence', ())
        if st.checkbox(t(f'ev{i}'), key=key):
            available.append(item)
    st.session_state['report_selection'] = {'money_lost': 'Yes' if lost else 'No', 'evidence': tuple(available)}
    context = (st.session_state.get('assessment_id'), lost, tuple(available))
    if st.session_state.get('report_context') != context:
        st.session_state.pop('generated_report', None)
        st.session_state['report_context'] = context
    if st.button(t('generate'), type='primary', use_container_width=True, key='easy_report_generate'):
        try:
            st.session_state['generated_report'] = generate_incident_report(analysis, money_lost=lost, evidence_available=available)
        except Exception:
            st.error(t('error')); return
    report = st.session_state.get('generated_report')
    if report:
        st.download_button(t('download'), data=report['report_text'], file_name=report['filename'], mime='text/plain', use_container_width=True)


def home_page(t):
    st.title('FraudGuard AI')
    st.header(t('tagline'))
    st.write(t('intro'))
    for page, desc in [('message', 'message_desc'), ('payment', 'upi_desc'), ('url', 'url_desc'), ('email', 'email_desc'), ('help', 'lost')]:
        with st.container(border=True):
            st.subheader(t(page))
            st.write(t(desc))
            st.button(t(page), key='easy_go_'+page, use_container_width=True, type='primary' if page=='message' else 'secondary', on_click=lambda p=page: st.session_state.update(easy_nav=p))
    st.caption(t('prototype'))


def show_easy_mode():
    lang = st.sidebar.selectbox('Language / ಭಾಷೆ / भाषा', list(LANGUAGES), format_func=LANGUAGES.get, key='easy_language')
    def t(key): return tr(key, lang)
    st.sidebar.title('FraudGuard AI')
    st.sidebar.caption(t('tagline'))
    page = st.sidebar.radio(t('nav'), PAGES, format_func=t, key='easy_nav')
    st.sidebar.caption(t('theme_hint'))
    st.sidebar.caption(t('prototype'))
    if page == 'home': home_page(t)
    elif page == 'message': message_page(t)
    elif page == 'payment': payment_page(t)
    elif page == 'url':
        from frontend.link_email_analysis import url_page
        url_page(t)
    elif page == 'email':
        from frontend.link_email_analysis import email_page
        email_page(t)
    elif page == 'help': report_page(t)
