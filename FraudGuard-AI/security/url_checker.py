"""Offline structural URL screening. Never resolves, opens or fetches URLs."""
import ipaddress
import re
from urllib.parse import urlsplit

MAX_URL = 2048
LABEL = re.compile(r'^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$', re.I)
SHORTENERS = {'bit.ly', 'tinyurl.com', 't.co', 'is.gd', 'cutt.ly', 'rb.gy'}
LINK_PATTERN = re.compile(r'(?i)(?<![\w@])(?:https?://|www\.)[^\s<>"\']+')


def check_url(value):
    invalid = {'valid': False, 'flags': (), 'decision': 'Insufficient Information'}
    if not isinstance(value, str) or len(value) > MAX_URL:
        return invalid
    value = value.strip()
    if not value or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value) or '\\' in value:
        return invalid
    if not re.match(r'^https?://', value, re.I):
        if '://' in value or value.startswith(('/', '#')) or re.match(r'^[a-z][a-z0-9+.-]*:(?!\d)', value, re.I):
            return invalid
        value = 'https://' + value
        explicit = False
    else:
        explicit = True
    try:
        parts = urlsplit(value)
        if parts.scheme.lower() not in ('http','https') or not parts.hostname:
            return invalid
        port = parts.port
        if port == 0:
            return invalid
        raw_host = parts.hostname.rstrip('.')
        try:
            ipaddress.ip_address(raw_host)
            is_ip = True
            host = raw_host
        except ValueError:
            is_ip = False
            host = raw_host.encode('idna').decode('ascii').lower()
            if len(host) > 253 or '.' not in host or not all(LABEL.fullmatch(x) for x in host.split('.')):
                return invalid
    except (ValueError, UnicodeError):
        return invalid
    flags = []
    if explicit and parts.scheme.lower() == 'http': flags.append('url_http')
    if not explicit: flags.append('url_scheme_unknown')
    if parts.username is not None or parts.password is not None: flags.append('url_userinfo')
    if is_ip: flags.append('url_ip')
    if any(x.startswith('xn--') for x in host.split('.')) or not raw_host.isascii(): flags.append('url_idn')
    if host in SHORTENERS: flags.append('url_short')
    if port is not None and port != (443 if parts.scheme == 'https' else 80): flags.append('url_port')
    if '%' in parts.path or '%' in parts.query: flags.append('url_encoded')
    if len(host.split('.')) >= 5 and not is_ip: flags.append('url_many_labels')
    return {'valid': True, 'flags': tuple(flags), 'decision': 'Manual Verification Required' if flags else 'Low Detected Risk'}


def extract_links(text):
    """Recognizes explicit HTTP(S) or www links only; deliberately bounded."""
    return tuple(dict.fromkeys(m.group(0).rstrip('.,;!?)\u3002') for m in LINK_PATTERN.finditer(text[:10000])))
