"""Pasted email screening; no mailbox access or sender authentication."""
import re
from security.url_checker import check_url, extract_links, LABEL


def sender_domain(address):
    if not isinstance(address, str) or len(address) > 254 or address.count('@') != 1:
        return None
    local, domain = address.strip().rsplit('@', 1)
    if not re.fullmatch(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}", local) or local.startswith('.') or local.endswith('.') or '..' in local:
        return None
    try:
        domain = domain.encode('idna').decode('ascii').lower()
    except UnicodeError:
        return None
    if '.' not in domain or not all(LABEL.fullmatch(x) for x in domain.split('.')):
        return None
    return domain


def check_email(sender, subject, body, analyze_text, reply_to=''):
    """Use V4 as an English text proxy, not an email-trained classifier."""
    invalid = {'valid': False, 'flags': (), 'decision': 'Insufficient Information', 'ml': None}
    if not all(isinstance(x, str) for x in (sender, subject, body, reply_to)) or len(subject) > 300 or len(body) > 9500:
        return invalid
    text = (subject.strip() + '\n' + body.strip()).strip()
    if len(text) < 3:
        return invalid
    flags = []
    domain = sender_domain(sender)
    if not domain: flags.append('email_sender_invalid')
    elif any(x.startswith('xn--') for x in domain.split('.')): flags.append('url_idn')
    if reply_to.strip():
        reply_domain = sender_domain(reply_to)
        if not reply_domain: flags.append('email_reply_invalid')
        elif domain and reply_domain != domain: flags.append('email_reply_diff')
    links = extract_links(text)
    for link in links[:20]:
        result = check_url(link)
        flags.extend(result['flags'] if result['valid'] else ('url_invalid',))
    if len(links) > 20: flags.append('email_link_limit')
    ml = None
    try:
        candidate = analyze_text(text, source='SMS')
        if candidate.get('success') and candidate.get('decision') in ('Potential Fraud','Manual Verification Required','Low Detected Risk'):
            ml = candidate
    except Exception:
        pass
    if ml is None: flags.append('email_ml_unavailable')
    decision = ('Potential Fraud' if ml and ml['decision'] == 'Potential Fraud' else
                'Manual Verification Required' if flags or not ml or ml['decision'] != 'Low Detected Risk' else 'Low Detected Risk')
    # Do not return sender, reply-to, raw text or URLs. Only minimal ML metadata.
    safe_ml = None if ml is None else {'decision': ml['decision'], 'risk_score': ml.get('risk_score'),
        'category': ml.get('category', 'Unknown'), 'indicators': tuple(x.get('indicator') for x in ml.get('indicators',[]) if isinstance(x,dict))}
    return {'valid': True, 'flags': tuple(dict.fromkeys(flags)), 'decision': decision, 'ml': safe_ml, 'link_count': len(links)}
