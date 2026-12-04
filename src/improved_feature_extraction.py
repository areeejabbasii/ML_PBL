"""
PhishGuard AI - Improved URL Feature Extraction Module

Extracts comprehensive, strictly numeric URL-only features (no network requests)
for phishing detection, addressing structural, lexical, domain, path,
obfuscation, suspicious keyword, and brand impersonation signals.

Safety guarantees:
- Never visits, resolves, or sends requests to any URL.
- Handles malformed, empty, or None inputs gracefully without raising.
- Returns deterministic, strictly numeric feature dictionaries (no NaN/Inf/str).
"""

import re
import math
import ipaddress
from urllib.parse import urlparse, parse_qs
from collections import Counter
from typing import Dict, Any, List, Set, Tuple

from feature_extraction import (
    calculate_entropy,
    is_valid_ip,
    normalize_url,
    URL_SHORTENERS,
)

# Normalize shortener set to lowercase once
_URL_SHORTENERS_LOWER: Set[str] = {s.lower() for s in URL_SHORTENERS}

# Expanded set of high-abuse / commonly phished TLDs
SUSPICIOUS_TLDS: Set[str] = {
    'tk', 'ml', 'ga', 'cf', 'gq', 'xyz', 'top', 'club', 'work',
    'link', 'click', 'country', 'stream', 'download', 'loan', 'win',
    'cricket', 'science', 'racing', 'party', 'review', 'trade', 'webcam',
    'icu', 'buzz', 'cyou', 'cfd', 'sbs', 'rest', 'monster', 'cam', 'pw',
    'site', 'online', 'space', 'live', 'fun', 'vip', 'fit', 'cc', 'ws',
    'info', 'biz', 'su',
}

# Common multi-part public suffixes so registrable domain & subdomain depth are accurate
MULTI_PART_PUBLIC_SUFFIXES: Set[str] = {
    'co.uk', 'org.uk', 'ac.uk', 'gov.uk', 'me.uk', 'net.uk',
    'com.au', 'net.au', 'org.au', 'edu.au', 'gov.au',
    'com.br', 'net.br', 'org.br', 'gov.br',
    'co.jp', 'ne.jp', 'or.jp', 'ac.jp', 'go.jp',
    'co.in', 'net.in', 'org.in', 'gen.in', 'firm.in', 'ind.in',
    'com.cn', 'net.cn', 'org.cn', 'gov.cn', 'edu.cn',
    'gov.tw', 'com.tw', 'org.tw', 'edu.tw',
    'co.kr', 'or.kr', 'go.kr', 'ne.kr',
    'com.mx', 'org.mx', 'gob.mx',
    'co.nz', 'org.nz', 'govt.nz',
    'co.za', 'org.za', 'gov.za',
    'com.sg', 'com.hk', 'com.tr', 'com.ar', 'com.ua',
}

# Free hosting / dynamic DNS platforms frequently abused for HTTPS phishing
FREE_HOSTING_SUFFIXES: Tuple[str, ...] = (
    'firebaseapp.com', 'web.app', 'weeblysite.com', 'weebly.com',
    'blogspot.com', 'wordpress.com', 'pantheonsite.io', 'workers.dev',
    'pages.dev', 'repl.co', 'netlify.app', 'herokuapp.com', 'vercel.app',
    'github.io', 'gitlab.io', 'glitch.me', 'wixsite.com', '000webhostapp.com',
    'ddns.net', 'duckdns.org', 'no-ip.com', 'no-ip.org', 'ngrok.io',
    'ngrok-free.app', 'azurewebsites.net', 'cloudfront.net', 's3.amazonaws.com',
    'myshopify.com', 'squarespace.com', 'godaddysites.com', 'trycloudflare.com',
    'surge.sh', 'onrender.com', 'fly.dev', 'webcindario.com', 'xsph.ru',
    'lima-city.de', 'mipaginaweb.us',
)

# Common TLDs used to detect misplaced TLDs in subdomains (e.g., paypal.com.evil.com)
COMMON_TLDS_FOR_SUBDOMAIN_CHECK: Set[str] = {
    'com', 'net', 'org', 'edu', 'gov', 'co', 'uk', 'us', 'ca', 'au',
    'de', 'fr', 'jp', 'cn', 'ru', 'br', 'in', 'it', 'nl', 'es', 'info', 'biz',
}

SUSPICIOUS_FILE_EXTENSIONS: Tuple[str, ...] = (
    '.php', '.exe', '.apk', '.zip', '.rar', '.scr', '.bat', '.cmd',
    '.vbs', '.js', '.jar', '.msi', '.dmg', '.iso', '.cgi', '.asp', '.aspx',
)

# Categorized suspicious keywords (split into token-only short words vs compound-safe words)
SUSPICIOUS_KEYWORDS_BY_CATEGORY: Dict[str, List[str]] = {
    'auth': ['login', 'signin', 'signon', 'authenticate', 'auth', 'sso', 'oauth', 'logon'],
    'security': ['secure', 'security', 'verify', 'verification', 'confirm', 'validate', 'validation', 'protect', 'recovery'],
    'account': ['account', 'profile', 'billing', 'invoice', 'wallet', 'password', 'credential', 'credentials', 'passcode', 'webscr'],
    'financial': ['bank', 'banking', 'payment', 'pay', 'creditcard', 'refund', 'transfer', 'transaction', 'remit'],
    'urgency_reward': [
        'urgent', 'immediate', 'suspended', 'locked', 'limited', 'disabled',
        'expire', 'expired', 'alert', 'warning', 'prize', 'winner', 'bonus',
        'gift', 'claim', 'free', 'reward', 'congratulations', 'update', 'renew', 'reset',
    ],
}

# Short keywords that must match as standalone alphanumeric tokens to avoid substring noise
_TOKEN_ONLY_KEYWORDS: Set[str] = {'auth', 'sso', 'bank', 'pay', 'gift', 'free'}

# Precompute flat keyword -> category lookup
_ALL_KEYWORDS: Dict[str, str] = {}
for _cat, _kws in SUSPICIOUS_KEYWORDS_BY_CATEGORY.items():
    for _kw in _kws:
        _ALL_KEYWORDS[_kw] = _cat

_SUBWORD_KEYWORDS: List[Tuple[str, str]] = [
    (kw, cat) for kw, cat in _ALL_KEYWORDS.items() if kw not in _TOKEN_ONLY_KEYWORDS
]

# Target brands commonly impersonated, paired with their canonical official domains.
# Note: Only unambiguous tokens (>=4 chars or exact token) are used so we don't trigger on 'x' or 'ig'.
TARGET_BRANDS: Dict[str, Dict[str, Any]] = {
    'paypal': {'tokens': ('paypal', 'pay-pal'), 'official_domains': {'paypal.com', 'paypal.me'}},
    'amazon': {'tokens': ('amazon', 'aws'), 'official_domains': {'amazon.com', 'amazon.co.uk', 'amazon.de', 'amazon.ca', 'amazon.in', 'amazon.co.jp', 'aws.amazon.com'}},
    'ebay': {'tokens': ('ebay',), 'official_domains': {'ebay.com', 'ebay.co.uk', 'ebay.de', 'ebay.com.au'}},
    'microsoft': {'tokens': ('microsoft', 'windows', 'outlook', 'office365', 'onedrive', 'livecom'), 'official_domains': {'microsoft.com', 'microsoftonline.com', 'live.com', 'outlook.com', 'office.com', 'office365.com', 'onedrive.com'}},
    'google': {'tokens': ('google', 'gmail', 'youtube'), 'official_domains': {'google.com', 'accounts.google.com', 'gmail.com', 'youtube.com', 'google.co.uk'}},
    'apple': {'tokens': ('apple', 'icloud', 'itunes', 'appstore'), 'official_domains': {'apple.com', 'icloud.com', 'itunes.com'}},
    'facebook': {'tokens': ('facebook',), 'official_domains': {'facebook.com', 'fb.com', 'messenger.com'}},
    'instagram': {'tokens': ('instagram',), 'official_domains': {'instagram.com'}},
    'netflix': {'tokens': ('netflix',), 'official_domains': {'netflix.com'}},
    'dropbox': {'tokens': ('dropbox',), 'official_domains': {'dropbox.com'}},
    'adobe': {'tokens': ('adobe', 'acrobat'), 'official_domains': {'adobe.com'}},
    'spotify': {'tokens': ('spotify',), 'official_domains': {'spotify.com'}},
    'whatsapp': {'tokens': ('whatsapp',), 'official_domains': {'whatsapp.com'}},
    'linkedin': {'tokens': ('linkedin',), 'official_domains': {'linkedin.com'}},
    'chase': {'tokens': ('chasebank', 'chase'), 'official_domains': {'chase.com'}, 'token_only': {'chase'}},
    'wellsfargo': {'tokens': ('wellsfargo',), 'official_domains': {'wellsfargo.com'}},
    'bankofamerica': {'tokens': ('bankofamerica',), 'official_domains': {'bankofamerica.com'}},
    'citibank': {'tokens': ('citibank',), 'official_domains': {'citibank.com', 'citi.com'}},
    'hsbc': {'tokens': ('hsbc',), 'official_domains': {'hsbc.com', 'hsbc.co.uk'}},
    'barclays': {'tokens': ('barclays', 'barclaysbank'), 'official_domains': {'barclays.co.uk', 'barclays.com'}},
    'commbank': {'tokens': ('commbank',), 'official_domains': {'commbank.com.au'}},
    'dhl': {'tokens': ('dhl',), 'official_domains': {'dhl.com'}, 'token_only': {'dhl'}},
    'fedex': {'tokens': ('fedex',), 'official_domains': {'fedex.com'}},
    'usps': {'tokens': ('usps',), 'official_domains': {'usps.com'}, 'token_only': {'usps'}},
    'binance': {'tokens': ('binance',), 'official_domains': {'binance.com'}},
    'coinbase': {'tokens': ('coinbase',), 'official_domains': {'coinbase.com'}},
    'metamask': {'tokens': ('metamask',), 'official_domains': {'metamask.io'}},
    'steam': {'tokens': ('steampowered', 'steamcommunity'), 'official_domains': {'steampowered.com', 'steamcommunity.com'}},
}

_TOKEN_SPLIT_RE = re.compile(r'[^a-z0-9]+')
_ENCODED_CHAR_RE = re.compile(r'%[0-9A-Fa-f]{2}')
_HEX_OR_INT_IP_RE = re.compile(r'^(?:0x[0-9a-f]+(?:\.0x[0-9a-f]+)*|[0-9]{8,10})$', re.IGNORECASE)
_SCHEME_PREFIX_RE = re.compile(r'^(https?|ftps?)://', re.IGNORECASE)


def _split_domain(hostname: str) -> Tuple[str, str, str, int]:
    """
    Split hostname into (subdomain_str, registrable_domain, tld, num_subdomains).
    Handles common multi-part public suffixes such as co.uk and com.au.
    """
    if not hostname:
        return '', '', '', 0

    host = hostname.strip('.').lower()
    parts = [p for p in host.split('.') if p]
    if not parts:
        return '', '', '', 0

    if len(parts) == 1:
        return '', host, parts[0], 0

    last_two = f"{parts[-2]}.{parts[-1]}"
    if len(parts) >= 3 and last_two in MULTI_PART_PUBLIC_SUFFIXES:
        reg_domain = f"{parts[-3]}.{last_two}"
        subdomains = parts[:-3]
        tld = last_two
    else:
        reg_domain = last_two
        subdomains = parts[:-2]
        tld = parts[-1]

    return '.'.join(subdomains), reg_domain, tld, len(subdomains)


_FREE_HOSTING_SET: Set[str] = set(FREE_HOSTING_SUFFIXES)

def _is_ip_like(hostname: str) -> bool:
    """Check standard IPv4/IPv6 as well as hex/decimal integer obfuscated IP hostnames."""
    if not hostname:
        return False
    clean_host = hostname.strip('[]')
    if not clean_host:
        return False
    # Fast guard: standard IPv4/hex/decimal starts with digit; IPv6 contains ':'
    if not (clean_host[0].isdigit() or ':' in clean_host):
        return False
    if is_valid_ip(clean_host):
        return True
    # Handle host:port for IPv4 if port wasn't already stripped
    if clean_host.count(':') == 1:
        host_only = clean_host.split(':')[0]
        if is_valid_ip(host_only):
            return True
        clean_host = host_only
    if _HEX_OR_INT_IP_RE.match(clean_host):
        return True
    return False


def _analyze_url_core(url: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Compute both strictly numeric features and human-readable diagnostics in one pass.
    """
    features: Dict[str, Any] = {
        # Basic structural lengths
        'url_length': 0,
        'domain_length': 0,
        'path_length': 0,
        'query_length': 0,
        'fragment_length': 0,

        # Special character counts
        'num_dots': 0,
        'num_hyphens': 0,
        'num_underscores': 0,
        'num_slashes': 0,
        'num_question_marks': 0,
        'num_equal_signs': 0,
        'num_ampersands': 0,
        'num_at_symbols': 0,
        'num_percent_symbols': 0,

        # Character distribution
        'num_digits': 0,
        'num_letters': 0,
        'digit_ratio': 0.0,
        'letter_ratio': 0.0,
        'special_char_ratio': 0.0,
        'consonant_vowel_ratio': 0.0,
        'max_char_repetition': 0,
        'entropy': 0.0,

        # Domain & TLD structure
        'num_subdomains': 0,
        'has_nested_subdomains': 0,
        'tld_length': 0,
        'has_suspicious_tld': 0,
        'is_free_hosting_domain': 0,
        'num_hyphens_in_domain': 0,
        'num_digits_in_domain': 0,
        'domain_digit_ratio': 0.0,
        'domain_entropy': 0.0,
        'max_domain_label_length': 0,
        'has_punycode': 0,
        'has_misplaced_tld': 0,

        # IP, protocol, & obfuscation indicators
        'is_ip_address': 0,
        'has_port': 0,
        'is_https': 0,
        'has_explicit_scheme': 0,
        'has_https_in_domain_or_path': 0,
        'has_url_shortener': 0,
        'has_userinfo_in_url': 0,
        'num_encoded_chars': 0,
        'encoding_ratio': 0.0,

        # Path, query, & fragment characteristics
        'path_depth': 0,
        'has_nonempty_path': 0,
        'path_entropy': 0.0,
        'path_digit_count': 0,
        'has_double_slash_in_path': 0,
        'has_suspicious_file_ext': 0,
        'num_query_params': 0,
        'has_fragment': 0,

        # Suspicious keywords (clean token + subword)
        'suspicious_keyword_count': 0,
        'suspicious_keywords_in_domain': 0,
        'suspicious_keywords_in_path': 0,
        'kw_auth_count': 0,
        'kw_security_count': 0,
        'kw_account_count': 0,
        'kw_financial_count': 0,
        'kw_urgency_reward_count': 0,
        'keyword_density': 0.0,
        'high_risk_keyword_combo': 0,

        # Brand impersonation indicators
        'brand_mention_count': 0,
        'has_brand_in_subdomain': 0,
        'has_brand_in_domain_spoof': 0,
        'has_brand_in_path': 0,
        'has_brand_with_suspicious_keyword': 0,
        'is_official_brand_domain': 0,
    }

    diagnostics: Dict[str, Any] = {
        'normalized_url': '',
        'hostname': '',
        'registrable_domain': '',
        'subdomain': '',
        'tld': '',
        'detected_brands': [],
        'matched_keywords': [],
        'is_free_hosting': False,
        'is_official_brand_domain': False,
    }

    if not url or not isinstance(url, str):
        return features, diagnostics

    clean_url = url.strip()
    if not clean_url:
        return features, diagnostics

    try:
        has_scheme = 1 if _SCHEME_PREFIX_RE.match(clean_url) else 0
        url_normalized = normalize_url(clean_url)
        diagnostics['normalized_url'] = url_normalized

        parsed = urlparse(url_normalized)
        hostname = (parsed.hostname or '').lower()
        path = parsed.path or ''
        query = parsed.query or ''
        fragment = parsed.fragment or ''

        diagnostics['hostname'] = hostname

        # Basic lengths (measured on trimmed input URL consistently)
        url_len = len(clean_url)
        features['url_length'] = url_len
        features['domain_length'] = len(hostname)
        features['path_length'] = len(path)
        features['query_length'] = len(query)
        features['fragment_length'] = len(fragment)
        features['has_explicit_scheme'] = has_scheme
        features['is_https'] = 1 if parsed.scheme.lower() == 'https' else 0

        # Port and userinfo checks
        try:
            features['has_port'] = 1 if parsed.port is not None else 0
        except ValueError:
            features['has_port'] = 1
        features['has_userinfo_in_url'] = 1 if (parsed.username is not None or '@' in (parsed.netloc or '')) else 0

        # Character counts on trimmed URL
        features['num_dots'] = clean_url.count('.')
        features['num_hyphens'] = clean_url.count('-')
        features['num_underscores'] = clean_url.count('_')
        features['num_slashes'] = clean_url.count('/')
        features['num_question_marks'] = clean_url.count('?')
        features['num_equal_signs'] = clean_url.count('=')
        features['num_ampersands'] = clean_url.count('&')
        features['num_at_symbols'] = clean_url.count('@')
        features['num_percent_symbols'] = clean_url.count('%')

        num_digits = sum(1 for c in clean_url if c.isdigit())
        num_letters = sum(1 for c in clean_url if c.isalpha())
        features['num_digits'] = num_digits
        features['num_letters'] = num_letters

        if url_len > 0:
            features['digit_ratio'] = num_digits / url_len
            features['letter_ratio'] = num_letters / url_len
            special_chars = (
                features['num_dots'] + features['num_hyphens'] + features['num_underscores']
                + features['num_question_marks'] + features['num_equal_signs']
                + features['num_ampersands'] + features['num_at_symbols']
            )
            features['special_char_ratio'] = special_chars / url_len

        features['entropy'] = calculate_entropy(clean_url)

        # Max consecutive character repetition (excluding scheme '://' and 'www.' prefix)
        rep_target = _SCHEME_PREFIX_RE.sub('', clean_url.lower())
        if rep_target.startswith('www.'):
            rep_target = rep_target[4:]
        max_rep = 1 if rep_target else 0
        cur_rep = 1
        for i in range(1, len(rep_target)):
            if rep_target[i] == rep_target[i - 1]:
                cur_rep += 1
                if cur_rep > max_rep:
                    max_rep = cur_rep
            else:
                cur_rep = 1
        features['max_char_repetition'] = max_rep

        # Percent encoding
        encoded_matches = _ENCODED_CHAR_RE.findall(clean_url)
        features['num_encoded_chars'] = len(encoded_matches)
        if url_len > 0:
            features['encoding_ratio'] = features['num_encoded_chars'] / url_len

        # Domain & IP structure
        is_ip = _is_ip_like(hostname)
        features['is_ip_address'] = 1 if is_ip else 0

        subdomain_str, reg_domain, tld, num_subdomains = '', '', '', 0
        if hostname:
            features['num_hyphens_in_domain'] = hostname.count('-')
            dom_digits = sum(1 for c in hostname if c.isdigit())
            features['num_digits_in_domain'] = dom_digits
            features['domain_digit_ratio'] = dom_digits / len(hostname)
            features['domain_entropy'] = calculate_entropy(hostname)
            features['has_punycode'] = 1 if 'xn--' in hostname else 0
            features['has_url_shortener'] = 1 if hostname in _URL_SHORTENERS_LOWER else 0

            vowels = sum(1 for c in hostname if c in 'aeiou')
            consonants = sum(1 for c in hostname if c.isalpha() and c not in 'aeiou')
            if vowels > 0:
                features['consonant_vowel_ratio'] = consonants / vowels
            else:
                features['consonant_vowel_ratio'] = float(consonants)

            if not is_ip:
                labels = [p for p in hostname.split('.') if p]
                if labels:
                    features['max_domain_label_length'] = max(len(p) for p in labels)
                subdomain_str, reg_domain, tld, num_subdomains = _split_domain(hostname)
                features['num_subdomains'] = num_subdomains
                features['has_nested_subdomains'] = 1 if num_subdomains > 1 else 0
                tld_base = tld.split('.')[-1] if tld else ''
                features['tld_length'] = len(tld_base)
                features['has_suspicious_tld'] = 1 if tld_base in SUSPICIOUS_TLDS else 0

                # Misplaced TLD inside subdomain (e.g. paypal.com.evil.com, smtd.jp.quinyoung.cc)
                if subdomain_str:
                    sub_labels = subdomain_str.split('.')
                    if any(lbl in COMMON_TLDS_FOR_SUBDOMAIN_CHECK for lbl in sub_labels):
                        features['has_misplaced_tld'] = 1

                # Free hosting platform check (O(1) set lookup on reg_domain or last 3 labels)
                is_free = (reg_domain in _FREE_HOSTING_SET) or (
                    len(labels) >= 3 and '.'.join(labels[-3:]) in _FREE_HOSTING_SET
                )
                features['is_free_hosting_domain'] = 1 if is_free else 0
                diagnostics['is_free_hosting'] = is_free

        diagnostics['registrable_domain'] = reg_domain
        diagnostics['subdomain'] = subdomain_str
        diagnostics['tld'] = tld

        # Path, query, fragment features
        path_segments = [seg for seg in path.split('/') if seg]
        features['path_depth'] = len(path_segments)
        features['has_nonempty_path'] = 1 if len(path) > 1 else 0
        if path:
            features['path_entropy'] = calculate_entropy(path)
            features['path_digit_count'] = sum(1 for c in path if c.isdigit())
            features['has_double_slash_in_path'] = 1 if '//' in path else 0
            path_lower = path.lower()
            features['has_suspicious_file_ext'] = 1 if any(path_lower.endswith(ext) for ext in SUSPICIOUS_FILE_EXTENSIONS) else 0

        if query:
            features['num_query_params'] = len(parse_qs(query, keep_blank_values=True))
        features['has_fragment'] = 1 if fragment else 0

        # Misleading 'https' token inside domain or path
        rest_for_https = f"{hostname}{path}".lower()
        features['has_https_in_domain_or_path'] = 1 if 'https' in rest_for_https else 0

        # Keyword extraction using clean tokenization + compound-safe subword matching
        domain_lower = hostname
        path_query_lower = f"{path}?{query}".lower() if query else path.lower()
        domain_tokens = set(t for t in _TOKEN_SPLIT_RE.split(domain_lower) if t)
        path_tokens = set(t for t in _TOKEN_SPLIT_RE.split(path_query_lower) if t)
        all_tokens = domain_tokens | path_tokens

        cat_counts = {cat: 0 for cat in SUSPICIOUS_KEYWORDS_BY_CATEGORY}
        matched_kws: List[str] = []
        kw_in_domain = 0
        kw_in_path = 0

        for kw, cat in _ALL_KEYWORDS.items():
            if kw in _TOKEN_ONLY_KEYWORDS:
                in_dom = kw in domain_tokens
                in_pth = kw in path_tokens
            else:
                in_dom = (kw in domain_tokens) or (kw in domain_lower)
                in_pth = (kw in path_tokens) or (kw in path_query_lower)

            if in_dom:
                kw_in_domain += 1
            if in_pth:
                kw_in_path += 1
            if in_dom or in_pth:
                cat_counts[cat] += 1
                matched_kws.append(kw)

        total_kw = len(matched_kws)
        features['suspicious_keyword_count'] = total_kw
        features['suspicious_keywords_in_domain'] = kw_in_domain
        features['suspicious_keywords_in_path'] = kw_in_path
        features['kw_auth_count'] = cat_counts['auth']
        features['kw_security_count'] = cat_counts['security']
        features['kw_account_count'] = cat_counts['account']
        features['kw_financial_count'] = cat_counts['financial']
        features['kw_urgency_reward_count'] = cat_counts['urgency_reward']
        if url_len > 0:
            features['keyword_density'] = total_kw / url_len

        high_risk_combos = 0
        if cat_counts['auth'] > 0 and cat_counts['security'] > 0:
            high_risk_combos += 1
        if cat_counts['financial'] > 0 and (cat_counts['urgency_reward'] > 0 or cat_counts['security'] > 0):
            high_risk_combos += 1
        if cat_counts['account'] > 0 and (cat_counts['security'] > 0 or cat_counts['urgency_reward'] > 0):
            high_risk_combos += 1
        features['high_risk_keyword_combo'] = high_risk_combos
        diagnostics['matched_keywords'] = sorted(matched_kws)

        # Brand impersonation analysis
        detected_brands: List[str] = []
        official_match = False
        brand_in_sub = False
        brand_in_dom_spoof = False
        brand_in_pth = False

        reg_domain_root = reg_domain.split('.')[0] if reg_domain else ''
        subdomain_tokens = set(_TOKEN_SPLIT_RE.split(subdomain_str)) if subdomain_str else set()
        reg_domain_tokens = set(_TOKEN_SPLIT_RE.split(reg_domain_root)) if reg_domain_root else set()
        userinfo_lower = (parsed.username or '').lower()
        userinfo_tokens = set(t for t in _TOKEN_SPLIT_RE.split(userinfo_lower) if t) if userinfo_lower else set()

        for brand, meta in TARGET_BRANDS.items():
            tokens = meta['tokens']
            token_only = meta.get('token_only', set())
            official_domains = meta['official_domains']

            matched_brand = False
            in_sub = False
            in_reg = False
            in_pth = False
            in_userinfo = False

            for tok in tokens:
                if tok in token_only:
                    tok_in_sub = tok in subdomain_tokens
                    tok_in_reg = tok in reg_domain_tokens
                    tok_in_pth = tok in path_tokens
                    tok_in_ui = tok in userinfo_tokens
                else:
                    tok_in_sub = tok in subdomain_str
                    tok_in_reg = tok in reg_domain_root
                    tok_in_pth = tok in path_query_lower
                    tok_in_ui = tok in userinfo_lower

                if tok_in_sub or tok_in_reg or tok_in_pth or tok_in_ui:
                    matched_brand = True
                    in_sub = in_sub or tok_in_sub
                    in_reg = in_reg or tok_in_reg
                    in_pth = in_pth or tok_in_pth
                    in_userinfo = in_userinfo or tok_in_ui

            if matched_brand:
                detected_brands.append(brand)
                is_official = (
                    not in_userinfo
                    and ((hostname in official_domains) or (reg_domain in official_domains))
                )
                if is_official:
                    official_match = True
                else:
                    if in_sub or in_userinfo:
                        brand_in_sub = True
                    if in_reg:
                        # Brand in registrable domain that is NOT the official domain (e.g. paypal-login.com)
                        brand_in_dom_spoof = True
                    if in_pth:
                        brand_in_pth = True

        features['brand_mention_count'] = len(detected_brands)
        features['is_official_brand_domain'] = 1 if official_match else 0
        features['has_brand_in_subdomain'] = 1 if brand_in_sub else 0
        features['has_brand_in_domain_spoof'] = 1 if brand_in_dom_spoof else 0
        features['has_brand_in_path'] = 1 if brand_in_pth else 0
        features['has_brand_with_suspicious_keyword'] = (
            1 if (detected_brands and not official_match and total_kw > 0) else 0
        )

        diagnostics['detected_brands'] = sorted(detected_brands)
        diagnostics['is_official_brand_domain'] = official_match

    except Exception:
        pass

    return features, diagnostics


def extract_enhanced_url_features(url: str) -> Dict[str, Any]:
    """Extract strictly numeric enhanced URL features without making network requests."""
    features, _ = _analyze_url_core(url)
    return features


def extract_url_diagnostics(url: str) -> Dict[str, Any]:
    """Extract human-readable URL structure & security diagnostics for UI and explanations."""
    _, diagnostics = _analyze_url_core(url)
    return diagnostics


def get_enhanced_feature_names() -> List[str]:
    """Return ordered list of enhanced numeric feature names."""
    return list(extract_enhanced_url_features("http://example.com").keys())


def extract_enhanced_features_batch(urls: List[str]) -> List[Dict[str, Any]]:
    """Extract enhanced features for a batch of URLs."""
    return [extract_enhanced_url_features(u) for u in urls]
