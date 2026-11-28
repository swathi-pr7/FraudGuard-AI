"""Optional translation of redacted demo text. No calls unless explicitly requested."""
import os
import unicodedata
import requests

ENDPOINT = 'https://translation.googleapis.com/language/translate/v2'
MAX_TEXT = 3000
LANGUAGES = frozenset(('kn', 'hi'))


class TranslationError(Exception):
    """A safe, non-sensitive failure; never expose provider response or key."""


def translate_message(text, source, *, consent=False, api_key=None):
    if consent is not True:
        raise TranslationError('consent')
    if source not in LANGUAGES or not isinstance(text, str) or not 3 <= len(text.strip()) <= MAX_TEXT or len(text) > MAX_TEXT:
        raise TranslationError('input')
    key = (api_key if api_key is not None else os.environ.get('FRAUDGUARD_TRANSLATION_API_KEY', '')).strip()
    if not key:
        raise TranslationError('configuration')
    try:
        response = requests.post(ENDPOINT, params={'key': key}, json={'q': text.strip(), 'source': source, 'target': 'en', 'format': 'text'}, timeout=(5, 20), allow_redirects=False)
        if response.status_code != 200:
            raise TranslationError('service')
        translated = response.json()['data']['translations'][0]['translatedText']
        if not isinstance(translated, str) or not 3 <= len(translated.strip()) <= 10000:
            raise TranslationError('result')
        # Same conservative script check as simple-mode input.
        if any(c.isalpha() and 'LATIN' not in unicodedata.name(c, '') for c in unicodedata.normalize('NFKC', translated)):
            raise TranslationError('result')
        return translated.strip()
    except TranslationError:
        raise
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
        raise TranslationError('service') from None
