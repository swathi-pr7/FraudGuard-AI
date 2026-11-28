"""Optional OCR on the simple message page; analysis remains explicit."""
import streamlit as st
from core.screenshot_ocr import OCRError, extract_text, executable, MAX_TEXT, MAX_BYTES

def show_screenshot_panel(t, clear_assessment):
    def invalidate():
        for key in ('easy_ocr_review', 'easy_ocr_confirm', 'easy_ocr_ready'):
            st.session_state.pop(key, None)
        clear_assessment()

    with st.expander(t('ocr_title')):
        st.caption(t('ocr_scope'))
        st.caption(t('ocr_privacy'))
        if not executable():
            st.info(t('ocr_unavailable'))
            return
        lang = st.selectbox(t('ocr_language'), ['en', 'kn', 'hi'], format_func=lambda x: {'en':'English', 'kn':'ಕನ್ನಡ', 'hi':'हिन्दी'}[x], key='easy_ocr_language', on_change=invalidate)
        consent = st.checkbox(t('ocr_consent'), key='easy_ocr_consent', on_change=invalidate)
        image = st.file_uploader(t('ocr_upload'), type=['png', 'jpg', 'jpeg'], key='easy_ocr_image', on_change=invalidate, disabled=not consent)
        if st.button(t('ocr_extract'), key='easy_ocr_extract', disabled=not consent or image is None):
            invalidate()
            try:
                if image.size > MAX_BYTES:
                    raise OCRError('Too large')
                with st.spinner(t('ocr_working')):
                    st.session_state['easy_ocr_review'] = extract_text(image.getvalue(), lang)
                st.session_state['easy_ocr_ready'] = True
            except OCRError:
                st.warning(t('ocr_failed'))
        if consent and st.session_state.get('easy_ocr_ready'):
            st.caption(t('ocr_review_note'))
            text = st.text_area(t('ocr_review'), key='easy_ocr_review', max_chars=MAX_TEXT, on_change=lambda: st.session_state.pop('easy_ocr_confirm', None))
            if lang == 'en':
                confirm = st.checkbox(t('ocr_confirm'), key='easy_ocr_confirm')
                if st.button(t('ocr_apply'), key='easy_ocr_apply', disabled=not confirm or not text.strip()):
                    clear_assessment()
                    st.session_state['easy_message'] = text.strip()
                    st.success(t('ocr_applied'))
            else:
                st.info(t('ocr_translate'))
