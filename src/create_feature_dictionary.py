"""
PhishGuard AI - Feature Dictionary Generator
Creates comprehensive documentation for all extracted features.
"""

import pandas as pd
from pathlib import Path

def create_feature_dictionary():
    """Create feature dictionary with descriptions."""
    
    features = [
        # Basic structure features
        {
            'feature_name': 'url_length',
            'description': 'Total character count of the URL',
            'extraction_method': 'len(url)',
            'data_type': 'Integer',
            'relevance': 'Phishing URLs are often longer due to obfuscation attempts'
        },
        {
            'feature_name': 'domain_length',
            'description': 'Character count of the domain name',
            'extraction_method': 'urlparse(url).hostname',
            'data_type': 'Integer',
            'relevance': 'Legitimate domains are usually shorter and memorable'
        },
        {
            'feature_name': 'path_length',
            'description': 'Character count of the URL path',
            'extraction_method': 'urlparse(url).path',
            'data_type': 'Integer',
            'relevance': 'Deep paths may indicate hidden malicious pages'
        },
        {
            'feature_name': 'query_length',
            'description': 'Character count of query string',
            'extraction_method': 'urlparse(url).query',
            'data_type': 'Integer',
            'relevance': 'Long query strings may hide tracking or injection attempts'
        },
        {
            'feature_name': 'fragment_length',
            'description': 'Character count of URL fragment',
            'extraction_method': 'urlparse(url).fragment',
            'data_type': 'Integer',
            'relevance': 'Unusual fragments may indicate obfuscation'
        },
        
        # Character count features
        {
            'feature_name': 'num_dots',
            'description': 'Number of dots (.) in URL',
            'extraction_method': 'url.count(".")',
            'data_type': 'Integer',
            'relevance': 'Excessive dots may indicate subdomain abuse'
        },
        {
            'feature_name': 'num_hyphens',
            'description': 'Number of hyphens (-) in URL',
            'extraction_method': 'url.count("-")',
            'data_type': 'Integer',
            'relevance': 'Multiple hyphens often used in suspicious domains'
        },
        {
            'feature_name': 'num_underscores',
            'description': 'Number of underscores (_) in URL',
            'extraction_method': 'url.count("_")',
            'data_type': 'Integer',
            'relevance': 'Underscores are rare in legitimate domains'
        },
        {
            'feature_name': 'num_slashes',
            'description': 'Number of forward slashes (/) in URL',
            'extraction_method': 'url.count("/")',
            'data_type': 'Integer',
            'relevance': 'Excessive slashes indicate deep directory structures'
        },
        {
            'feature_name': 'num_question_marks',
            'description': 'Number of question marks (?) in URL',
            'extraction_method': 'url.count("?")',
            'data_type': 'Integer',
            'relevance': 'Multiple query strings are unusual'
        },
        {
            'feature_name': 'num_equal_signs',
            'description': 'Number of equal signs (=) in URL',
            'extraction_method': 'url.count("=")',
            'data_type': 'Integer',
            'relevance': 'Indicates query parameters; excess may be suspicious'
        },
        {
            'feature_name': 'num_ampersands',
            'description': 'Number of ampersands (&) in URL',
            'extraction_method': 'url.count("&")',
            'data_type': 'Integer',
            'relevance': 'Multiple parameters; may indicate tracking or injection'
        },
        {
            'feature_name': 'num_at_symbols',
            'description': 'Number of @ symbols in URL',
            'extraction_method': 'url.count("@")',
            'data_type': 'Integer',
            'relevance': '@ in URLs often used to mislead users about domain'
        },
        {
            'feature_name': 'num_percent_symbols',
            'description': 'Number of percent signs (%) in URL',
            'extraction_method': 'url.count("%")',
            'data_type': 'Integer',
            'relevance': 'URL encoding; excessive encoding may hide malicious content'
        },
        
        # Character type features
        {
            'feature_name': 'num_digits',
            'description': 'Total count of numeric digits in URL',
            'extraction_method': 'sum(c.isdigit() for c in url)',
            'data_type': 'Integer',
            'relevance': 'Excessive digits may indicate auto-generated phishing URLs'
        },
        {
            'feature_name': 'num_letters',
            'description': 'Total count of alphabetic characters in URL',
            'extraction_method': 'sum(c.isalpha() for c in url)',
            'data_type': 'Integer',
            'relevance': 'Normal URLs have predictable letter distributions'
        },
        {
            'feature_name': 'digit_ratio',
            'description': 'Proportion of digits in URL (0-1)',
            'extraction_method': 'num_digits / url_length',
            'data_type': 'Float',
            'relevance': 'High ratio suggests generated or obfuscated URLs'
        },
        {
            'feature_name': 'letter_ratio',
            'description': 'Proportion of letters in URL (0-1)',
            'extraction_method': 'num_letters / url_length',
            'data_type': 'Float',
            'relevance': 'Normal ratio indicates human-readable domains'
        },
        
        # Domain features
        {
            'feature_name': 'num_subdomains',
            'description': 'Number of subdomains in URL',
            'extraction_method': 'len(hostname.split(".")) - 2',
            'data_type': 'Integer',
            'relevance': 'Excessive subdomains may indicate domain abuse'
        },
        {
            'feature_name': 'is_ip_address',
            'description': 'Binary indicator if domain is IP address',
            'extraction_method': 'ipaddress.ip_address(hostname)',
            'data_type': 'Binary (0/1)',
            'relevance': 'IP addresses instead of domains often indicate phishing'
        },
        {
            'feature_name': 'has_port',
            'description': 'Binary indicator if URL has port number',
            'extraction_method': 'urlparse(url).port is not None',
            'data_type': 'Binary (0/1)',
            'relevance': 'Non-standard ports may indicate malicious services'
        },
        {
            'feature_name': 'tld_length',
            'description': 'Length of top-level domain',
            'extraction_method': 'len(hostname.split(".")[-1])',
            'data_type': 'Integer',
            'relevance': 'Unusual TLD lengths may indicate new/suspicious TLDs'
        },
        
        # Security indicators
        {
            'feature_name': 'is_https',
            'description': 'Binary indicator if URL uses HTTPS',
            'extraction_method': 'urlparse(url).scheme == "https"',
            'data_type': 'Binary (0/1)',
            'relevance': 'HTTPS is more common in legitimate sites (not foolproof)'
        },
        {
            'feature_name': 'has_suspicious_tld',
            'description': 'Binary indicator for suspicious TLDs',
            'extraction_method': 'tld in SUSPICIOUS_TLDS',
            'data_type': 'Binary (0/1)',
            'relevance': 'Free or suspicious TLDs often used in phishing'
        },
        {
            'feature_name': 'entropy',
            'description': 'Shannon entropy of URL string',
            'extraction_method': 'Shannon entropy calculation',
            'data_type': 'Float',
            'relevance': 'High entropy suggests random/obfuscated URLs'
        },
        {
            'feature_name': 'has_url_shortener',
            'description': 'Binary indicator for URL shortener domains',
            'extraction_method': 'hostname in URL_SHORTENERS',
            'data_type': 'Binary (0/1)',
            'relevance': 'Shorteners hide destination; often used in phishing'
        },
        
        # Obfuscation detection
        {
            'feature_name': 'num_encoded_chars',
            'description': 'Count of percent-encoded characters',
            'extraction_method': 're.findall(r"%[0-9A-Fa-f]{2}", url)',
            'data_type': 'Integer',
            'relevance': 'Excessive encoding may hide malicious content'
        },
        {
            'feature_name': 'encoding_ratio',
            'description': 'Proportion of encoded characters (0-1)',
            'extraction_method': 'num_encoded_chars / url_length',
            'data_type': 'Float',
            'relevance': 'High encoding ratio suggests obfuscation'
        },
        {
            'feature_name': 'max_char_repetition',
            'description': 'Maximum consecutive repetition of any character',
            'extraction_method': 'Scan for longest character sequence',
            'data_type': 'Integer',
            'relevance': 'Unusual repetition may indicate generated URLs'
        },
        {
            'feature_name': 'suspicious_keyword_count',
            'description': 'Count of phishing-related keywords in URL',
            'extraction_method': 'Count matches in SUSPICIOUS_KEYWORDS',
            'data_type': 'Integer',
            'relevance': 'Keywords like "login", "verify" common in phishing'
        },
        
        # Additional features
        {
            'feature_name': 'num_query_params',
            'description': 'Number of query parameters in URL',
            'extraction_method': 'len(parse_qs(url.query))',
            'data_type': 'Integer',
            'relevance': 'Excessive parameters may indicate tracking or injection'
        },
        {
            'feature_name': 'has_fragment',
            'description': 'Binary indicator if URL has fragment (#)',
            'extraction_method': 'bool(urlparse(url).fragment)',
            'data_type': 'Binary (0/1)',
            'relevance': 'Fragments can be used to hide malicious redirects'
        },
        {
            'feature_name': 'special_char_ratio',
            'description': 'Proportion of special characters in URL',
            'extraction_method': 'special_chars / url_length',
            'data_type': 'Float',
            'relevance': 'High ratio indicates complex/obfuscated URLs'
        },
        {
            'feature_name': 'consonant_vowel_ratio',
            'description': 'Ratio of consonants to vowels in domain',
            'extraction_method': 'consonants / vowels',
            'data_type': 'Float',
            'relevance': 'Unusual ratios may indicate generated domain names'
        }
    ]
    
    # Create DataFrame
    df = pd.DataFrame(features)
    
    # Save to CSV
    output_path = 'reports/feature_dictionary.csv'
    Path('reports').mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"Feature dictionary created: {output_path}")
    print(f"Total features documented: {len(features)}")
    
    return df


if __name__ == "__main__":
    df = create_feature_dictionary()
    print("\nFeature Dictionary Preview:")
    print("=" * 80)
    print(df[['feature_name', 'description']].head(10).to_string(index=False))
