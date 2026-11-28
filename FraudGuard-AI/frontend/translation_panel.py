"""Explicit, optional translation before the existing English form."""
import streamlit as st
from core.offline_translation import translate_message, TranslationError, MAX_TEXT, is_available


def show_translation_panel(t, clear_assessment):
    def invalidate():
        st.session_state.pop('easy_trans_review', None)
        st.session_state.pop('easy_trans_ready', None)
        st.session_state.pop('easy_trans_confirm', None)

    with st.expander(t('trans_title')):
        st.caption(t('trans_scope'))
        st.caption(t('trans_privacy'))
        if not is_available():
            st.info(t('trans_unconfigured'))
            return
        source = st.selectbox(t('trans_language'), ['kn', 'hi'], format_func=lambda x: {'kn':'ಕನ್ನಡ', 'hi':'हिन्दी'}[x], key='easy_trans_language', on_change=invalidate)
        original = st.text_area(t('trans_original'), max_chars=MAX_TEXT, key='easy_trans_original', on_change=invalidate)
        consent = st.checkbox(t('trans_consent'), key='easy_trans_consent', on_change=invalidate)
        if st.button(t('trans_button'), key='easy_trans_submit', disabled=not consent):
            invalidate()
            if not original.strip():
                st.warning(t('empty'))
            else:
                try:
                    with st.spinner(t('trans_working')):
                        st.session_state['easy_trans_review'] = translate_message(original, source, consent=consent)
                    st.session_state['easy_trans_ready'] = True
                except TranslationError:
                    st.warning(t('trans_failed'))
        if st.session_state.get('easy_trans_ready') and consent:
            st.caption(t('trans_review_note'))
            review = st.text_area(t('trans_review'), max_chars=10000, key='easy_trans_review', on_change=lambda: st.session_state.pop('easy_trans_confirm', None))
            confirm = st.checkbox(t('trans_confirm'), key='easy_trans_confirm')
            if st.button(t('trans_apply'), key='easy_trans_apply', disabled=not confirm or not review.strip()):
                clear_assessment()
                st.session_state['easy_message'] = review.strip()
                st.success(t('trans_applied'))
        if st.button(t('trans_clear'), key='easy_trans_clear', on_click=lambda: (invalidate(), st.session_state.update(easy_trans_original='', easy_trans_consent=False))):
            pass
