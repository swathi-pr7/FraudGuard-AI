"""Simple-mode link and email screens. No unsafe HTML or clickable user links."""
import streamlit as st
from security.url_checker import check_url
from security.email_checker import check_email
from core.application_detector import analyze_application
from frontend.translations import ROWS


def show_screen_result(result, t, email=False):
    st.subheader(t('result'))
    decision = result['decision']
    if decision == 'Potential Fraud': st.error(t(decision))
    elif decision == 'Low Detected Risk': st.info(t(decision))
    else: st.warning(t(decision))
    st.caption(t('not_safe'))
    st.subheader(t('why'))
    flags = list(result['flags'])
    if not result['valid'] and not email: flags.append('url_invalid')
    ml = result.get('ml')
    aliases = {'upi_collect_risk':'upi_collect','authority_impersonation':'authority_claim','account_restriction':'account_threat'}
    if ml:
        for key in ml['indicators']:
            key = aliases.get(key, key)
            flags.append(key if key in ROWS else 'other_sign')
    if flags:
        for flag in dict.fromkeys(flags): st.write('• ' + t(flag))
    else: st.caption(t('none'))
    if email:
        st.write(t('links_found') + ': ' + str(result.get('link_count',0)))
        if ml:
            with st.expander(t('technical')):
                st.write('Existing English SMS/text proxy — not an email-trained model.')
                if ml['risk_score'] is not None: st.metric(t('score'), f"{ml['risk_score']:.2f}/100")
                st.write(t('category') + ': ' + t(ml['category']))
    st.subheader(t('actions'))
    for action in ('link_action','verify','private'): st.write('• ' + t(action))
    st.warning(t('lost'))
    st.link_button(t('portal'), 'https://cybercrime.gov.in/', use_container_width=True)
    st.caption(t('screen_note'))


def url_page(t):
    st.title(t('url')); st.write(t('url_desc')); st.caption(t('url_limit')); st.caption(t('private'))
    st.button(t('example'), key='url_demo', on_click=lambda: st.session_state.update(v5_url_input='http://192.0.2.10/verify'))
    with st.form('v5_url_form'):
        value = st.text_input(t('url_input'), key='v5_url_input', max_chars=2048)
        submit = st.form_submit_button(t('check'), type='primary', use_container_width=True)
    if submit:
        # A standalone screening must not leave an unrelated prior incident selected.
        from frontend.session_manager import clear_assessment
        clear_assessment()
        show_screen_result(check_url(value), t)


def fill_email():
    st.session_state.update(v5_sender='support@bank-verification.example', v5_reply='', v5_include_reply=False, v5_subject='Urgent account verification', v5_body='Your bank account will be blocked. Share your OTP immediately to verify your KYC. Visit http://192.0.2.10/verify.')


def email_page(t):
    from frontend.easy_mode import unsupported_script
    st.title(t('email')); st.write(t('email_desc')); st.caption(t('email_limit')); st.caption(t('english_only')); st.caption(t('private'))
    st.button(t('example'), key='email_demo', on_click=fill_email)
    include_reply = st.checkbox(t('email_include_reply'), key='v5_include_reply', value=False, help=t('email_reply_help'))
    with st.form('v5_email_form'):
        sender = st.text_input(t('email_sender'), key='v5_sender', max_chars=254)
        subject = st.text_input(t('email_subject'), key='v5_subject', max_chars=300)
        body = st.text_area(t('email_body'), key='v5_body', max_chars=9500, height=180)
        reply = st.text_input(t('email_reply'), key='v5_reply', max_chars=254, placeholder='name@example.com') if include_reply else ''
        submit = st.form_submit_button(t('check'), type='primary', use_container_width=True)
    if submit:
        from frontend.session_manager import clear_assessment
        clear_assessment()
        if unsupported_script(subject + body): st.warning(t('unsupported')); return
        if len((subject+' '+body).strip()) < 3: st.error(t('empty')); return
        show_screen_result(check_email(sender, subject, body, analyze_application, reply), t, email=True)
