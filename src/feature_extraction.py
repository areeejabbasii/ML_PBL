"""
PhishGuard AI - URL Feature Extraction Module
Extracts features from URL strings without visiting or accessing the URLs.

IMPORTANT SAFETY NOTES:
- This module NEVER visits or accesses URLs
- This module NEVER makes HTTP requests
- All analysis is performed on the URL string only
- Safe for analyzing potentially malicious URLs

Author: PhishGuard AI Team
Date: 2024
"""

import re
import math
import ipaddress
from urllib.parse import urlparse, parse_qs
from collections import Counter
from typing import Dict, Any, Optional


# Known URL shortening services
URL_SHORTENERS = {
    'bit.ly', 'goo.gl', 'tinyurl.com', 'ow.ly', 't.co', 'is.gd',
    'buff.ly', 'adf.ly', 'bit.do', 'short.to', 'tiny.cc', 'cli.gs',
    'pic.gd', 'DwarfURL.com', 'yfrog.com', 'migre.me', 'ff.im',
    'tiny.pl', 'url4.eu', 'tr.im', 'twit.ac', 'su.pr', 'twurl.nl',
    'snipurl.com', 'short.ie', 'BudURL.com', 'ping.fm', 'post.ly',
    'Just.as', 'bkite.com', 'snipr.com', 'fic.kr', 'loopt.us',
    'doiop.com', 'twitthis.com', 'htxt.it', 'AltURL.com', 'RedirX.com',
    'DigBig.com', 'short.to', 'x.co', 'scrnch.me', 'filoops.info',
    'vzturl.com', 'qr.net', 'linkbee.com', 'cutt.ly', 'shorte.st'
}

# Suspicious TLDs (commonly used in phishing)
SUSPICIOUS_TLDS = {
    'tk', 'ml', 'ga', 'cf', 'gq', 'xyz', 'top', 'club', 'work',
    'link', 'click', 'country', 'stream', 'download', 'loan', 'win',
    'cricket', 'science', 'racing', 'party', 'review', 'trade', 'webcam'
}

# Suspicious keywords often found in phishing URLs
SUSPICIOUS_KEYWORDS = [
    'login', 'signin', 'account', 'update', 'confirm', 'verify', 'secure',
    'banking', 'paypal', 'ebay', 'amazon', 'password', 'suspended',
    'locked', 'unusual', 'click', 'here', 'now', 'urgent', 'important',
    'alert', 'notification', 'verify', 'wallet', 'creditcard', 'payment',
    'invoice', 'billing', 'refund', 'prize', 'winner', 'congratulations',
    'free', 'bonus', 'gift', 'card', 'claim', 'expire', 'limited'
]


def calculate_entropy(text: str) -> float:
    """
    Calculate Shannon entropy of a string.
    Higher entropy = more random = potentially suspicious
    
    Args:
        text: Input string
        
    Returns:
        Shannon entropy value
    """
    if not text:
        return 0.0
    
    # Count character frequencies
    counter = Counter(text)
    length = len(text)
    
    # Calculate entropy
    entropy = 0.0
    for count in counter.values():
        probability = count / length
        if probability > 0:
            entropy -= probability * math.log2(probability)
    
    return entropy


def is_valid_ip(hostname: str) -> bool:
    """
    Check if hostname is a valid IP address (IPv4 or IPv6).
    
    Args:
        hostname: Hostname to check
        
    Returns:
        True if valid IP address, False otherwise
    """
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def normalize_url(url: str) -> str:
    """
    Normalize URL by adding scheme if missing.
    
    Args:
        url: Input URL string
        
    Returns:
        Normalized URL with scheme
    """
    if not url:
        return ""
    
    url = url.strip()
    
    # Add scheme if missing
    if not url.startswith(('http://', 'https://', 'ftp://', 'ftps://')):
        url = 'http://' + url
    
    return url


def extract_url_features(url: str) -> Dict[str, Any]:
    """
    Extract comprehensive features from a URL string without visiting it.
    
    This function is safe to use with potentially malicious URLs as it:
    - Never makes HTTP requests
    - Never visits or accesses the URL
    - Only analyzes the URL string structure
    
    Args:
        url: URL string to analyze
        
    Returns:
        Dictionary containing extracted features
        
    Example:
        >>> features = extract_url_features("https://example.com/path?query=1")
        >>> print(features['url_length'])
        39
    """
    
    # Initialize feature dictionary with default values
    features = {
        # Basic structure features
        'url_length': 0,
        'domain_length': 0,
        'path_length': 0,
        'query_length': 0,
        'fragment_length': 0,
        
        # Character count features
        'num_dots': 0,
        'num_hyphens': 0,
        'num_underscores': 0,
        'num_slashes': 0,
        'num_question_marks': 0,
        'num_equal_signs': 0,
        'num_ampersands': 0,
        'num_at_symbols': 0,
        'num_percent_symbols': 0,
        
        # Character type features
        'num_digits': 0,
        'num_letters': 0,
        'digit_ratio': 0.0,
        'letter_ratio': 0.0,
        
        # Domain features
        'num_subdomains': 0,
        'is_ip_address': 0,
        'has_port': 0,
        'tld_length': 0,
        
        # Security indicators
        'is_https': 0,
        'has_suspicious_tld': 0,
        'entropy': 0.0,
        'has_url_shortener': 0,
        
        # Obfuscation detection
        'num_encoded_chars': 0,
        'encoding_ratio': 0.0,
        'max_char_repetition': 0,
        'suspicious_keyword_count': 0,
        
        # Additional features
        'num_query_params': 0,
        'has_fragment': 0,
        'special_char_ratio': 0.0,
        'consonant_vowel_ratio': 0.0
    }
    
    # Handle empty or None input
    if not url or not isinstance(url, str):
        return features
    
    try:
        # Normalize URL
        url_normalized = normalize_url(url)
        
        # Basic URL length
        features['url_length'] = len(url)
        
        # Parse URL
        parsed = urlparse(url_normalized)
        
        # Domain features
        hostname = parsed.hostname or parsed.netloc or ''
        features['domain_length'] = len(hostname)
        
        # Check if domain is IP address
        features['is_ip_address'] = 1 if is_valid_ip(hostname.split(':')[0]) else 0
        
        # Check for port
        features['has_port'] = 1 if parsed.port is not None else 0
        
        # Count subdomains
        if hostname and not features['is_ip_address']:
            # Remove port if present
            hostname_clean = hostname.split(':')[0]
            parts = hostname_clean.split('.')
            # Subdomain count = total parts - 2 (domain + TLD)
            features['num_subdomains'] = max(0, len(parts) - 2)
            
            # TLD length
            if len(parts) >= 1:
                tld = parts[-1].lower()
                features['tld_length'] = len(tld)
                features['has_suspicious_tld'] = 1 if tld in SUSPICIOUS_TLDS else 0
        
        # Path features
        path = parsed.path or ''
        features['path_length'] = len(path)
        
        # Query features
        query = parsed.query or ''
        features['query_length'] = len(query)
        
        # Count query parameters
        if query:
            query_params = parse_qs(query)
            features['num_query_params'] = len(query_params)
        
        # Fragment features
        fragment = parsed.fragment or ''
        features['fragment_length'] = len(fragment)
        features['has_fragment'] = 1 if fragment else 0
        
        # Character counting
        features['num_dots'] = url.count('.')
        features['num_hyphens'] = url.count('-')
        features['num_underscores'] = url.count('_')
        features['num_slashes'] = url.count('/')
        features['num_question_marks'] = url.count('?')
        features['num_equal_signs'] = url.count('=')
        features['num_ampersands'] = url.count('&')
        features['num_at_symbols'] = url.count('@')
        features['num_percent_symbols'] = url.count('%')
        
        # Character type analysis
        features['num_digits'] = sum(c.isdigit() for c in url)
        features['num_letters'] = sum(c.isalpha() for c in url)
        
        # Ratios
        if features['url_length'] > 0:
            features['digit_ratio'] = features['num_digits'] / features['url_length']
            features['letter_ratio'] = features['num_letters'] / features['url_length']
            
            # Special character ratio
            special_chars = features['num_dots'] + features['num_hyphens'] + \
                          features['num_underscores'] + features['num_question_marks'] + \
                          features['num_equal_signs'] + features['num_ampersands'] + \
                          features['num_at_symbols']
            features['special_char_ratio'] = special_chars / features['url_length']
        
        # Security indicators
        features['is_https'] = 1 if parsed.scheme == 'https' else 0
        
        # Check for URL shorteners
        hostname_lower = hostname.lower()
        features['has_url_shortener'] = 1 if hostname_lower in URL_SHORTENERS else 0
        
        # Calculate entropy
        features['entropy'] = calculate_entropy(url)
        
        # Obfuscation detection
        # Count encoded characters (% followed by hex digits)
        encoded_pattern = r'%[0-9A-Fa-f]{2}'
        encoded_matches = re.findall(encoded_pattern, url)
        features['num_encoded_chars'] = len(encoded_matches)
        
        if features['url_length'] > 0:
            features['encoding_ratio'] = features['num_encoded_chars'] / features['url_length']
        
        # Maximum character repetition
        if url:
            max_repetition = 1
            current_repetition = 1
            for i in range(1, len(url)):
                if url[i] == url[i-1]:
                    current_repetition += 1
                    max_repetition = max(max_repetition, current_repetition)
                else:
                    current_repetition = 1
            features['max_char_repetition'] = max_repetition
        
        # Suspicious keyword count
        url_lower = url.lower()
        features['suspicious_keyword_count'] = sum(
            1 for keyword in SUSPICIOUS_KEYWORDS if keyword in url_lower
        )
        
        # Consonant-vowel ratio in domain (linguistic feature)
        if hostname and features['num_letters'] > 0:
            vowels = sum(1 for c in hostname.lower() if c in 'aeiou')
            consonants = sum(1 for c in hostname.lower() if c.isalpha() and c not in 'aeiou')
            if vowels > 0:
                features['consonant_vowel_ratio'] = consonants / vowels
            else:
                features['consonant_vowel_ratio'] = consonants
    
    except Exception as e:
        # If parsing fails, return default features
        # Log error in production environment
        pass
    
    return features


def extract_features_batch(urls: list) -> list:
    """
    Extract features from multiple URLs.
    
    Args:
        urls: List of URL strings
        
    Returns:
        List of feature dictionaries
    """
    return [extract_url_features(url) for url in urls]


def get_feature_names() -> list:
    """
    Get ordered list of feature names.
    
    Returns:
        List of feature names in consistent order
    """
    # Return features in consistent order
    dummy_features = extract_url_features("http://example.com")
    return list(dummy_features.keys())


def validate_features(features: Dict[str, Any]) -> bool:
    """
    Validate that all required features are present.
    
    Args:
        features: Feature dictionary
        
    Returns:
        True if valid, False otherwise
    """
    expected_features = get_feature_names()
    
    # Check all features present
    if set(features.keys()) != set(expected_features):
        return False
    
    # Check no missing values
    if any(v is None for v in features.values()):
        return False
    
    return True


if __name__ == "__main__":
    # Example usage and testing
    print("PhishGuard AI - URL Feature Extraction Module")
    print("=" * 70)
    
    test_urls = [
        "https://www.google.com",
        "http://example.com/path?param=value",
        "https://suspicious-site.tk/login?user=test",
        "http://192.168.1.1:8080/admin",
        "https://very-long-subdomain.example.co.uk/path/to/resource?q=test&id=123"
    ]
    
    print("\nTest URLs:")
    for i, url in enumerate(test_urls, 1):
        print(f"{i}. {url}")
    
    print("\n" + "=" * 70)
    print("Feature Extraction Results:")
    print("=" * 70)
    
    for url in test_urls:
        print(f"\nURL: {url}")
        features = extract_url_features(url)
        print(f"  url_length: {features['url_length']}")
        print(f"  domain_length: {features['domain_length']}")
        print(f"  is_https: {features['is_https']}")
        print(f"  num_subdomains: {features['num_subdomains']}")
        print(f"  is_ip_address: {features['is_ip_address']}")
        print(f"  entropy: {features['entropy']:.2f}")
        print(f"  suspicious_keyword_count: {features['suspicious_keyword_count']}")
        print(f"  has_suspicious_tld: {features['has_suspicious_tld']}")
    
    print("\n" + "=" * 70)
    print(f"Total features extracted: {len(get_feature_names())}")
    print("Feature extraction module ready for use!")
