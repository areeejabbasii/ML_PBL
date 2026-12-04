"""
PhishGuard AI - Feature Extraction Test Suite

Tests the URL feature extraction module for:
- Correctness
- Robustness
- Consistency
- Safety

WARNING: These are test URLs only. Never visit these URLs.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from feature_extraction import (
    extract_url_features,
    get_feature_names,
    validate_features,
    calculate_entropy,
    is_valid_ip,
    normalize_url
)


def test_normal_https_url():
    """Test a normal HTTPS URL."""
    print("\n[TEST 1] Normal HTTPS URL")
    print("-" * 70)
    
    url = "https://www.example.com"
    features = extract_url_features(url)
    
    assert features['url_length'] == len(url), "URL length mismatch"
    assert features['is_https'] == 1, "Should detect HTTPS"
    assert features['domain_length'] > 0, "Domain length should be positive"
    assert features['num_dots'] >= 2, "Should have at least 2 dots"
    assert validate_features(features), "Features should be valid"
    
    print(f"✓ URL: {url}")
    print(f"✓ Length: {features['url_length']}")
    print(f"✓ HTTPS: {features['is_https']}")
    print(f"✓ Domain Length: {features['domain_length']}")
    print("✓ PASS")


def test_http_url():
    """Test an HTTP (non-HTTPS) URL."""
    print("\n[TEST 2] HTTP URL")
    print("-" * 70)
    
    url = "http://example.com/path"
    features = extract_url_features(url)
    
    assert features['is_https'] == 0, "Should not detect HTTPS"
    assert features['path_length'] > 0, "Should detect path"
    assert features['url_length'] == len(url), "URL length mismatch"
    
    print(f"✓ URL: {url}")
    print(f"✓ HTTPS: {features['is_https']}")
    print(f"✓ Path Length: {features['path_length']}")
    print("✓ PASS")


def test_many_subdomains():
    """Test URL with multiple subdomains."""
    print("\n[TEST 3] URL with Many Subdomains")
    print("-" * 70)
    
    url = "https://sub1.sub2.sub3.example.com/path"
    features = extract_url_features(url)
    
    assert features['num_subdomains'] >= 3, "Should detect multiple subdomains"
    assert features['num_dots'] >= 4, "Should have many dots"
    
    print(f"✓ URL: {url}")
    print(f"✓ Subdomains: {features['num_subdomains']}")
    print(f"✓ Dots: {features['num_dots']}")
    print("✓ PASS")


def test_ip_address_url():
    """Test URL containing an IP address."""
    print("\n[TEST 4] URL with IP Address")
    print("-" * 70)
    
    url = "http://192.168.1.1:8080/admin"
    features = extract_url_features(url)
    
    assert features['is_ip_address'] == 1, "Should detect IP address"
    assert features['has_port'] == 1, "Should detect port"
    assert features['path_length'] > 0, "Should detect path"
    
    print(f"✓ URL: {url}")
    print(f"✓ Is IP: {features['is_ip_address']}")
    print(f"✓ Has Port: {features['has_port']}")
    print("✓ PASS")


def test_suspicious_keywords():
    """Test URL with suspicious keywords."""
    print("\n[TEST 5] URL with Suspicious Keywords")
    print("-" * 70)
    
    url = "https://secure-login-verify.example.com/update-account?confirm=true"
    features = extract_url_features(url)
    
    assert features['suspicious_keyword_count'] > 0, "Should detect suspicious keywords"
    assert features['url_length'] == len(url), "URL length mismatch"
    
    print(f"✓ URL: {url}")
    print(f"✓ Suspicious Keywords: {features['suspicious_keyword_count']}")
    print(f"✓ URL Length: {features['url_length']}")
    print("✓ PASS")


def test_query_parameters():
    """Test URL with query parameters."""
    print("\n[TEST 6] URL with Query Parameters")
    print("-" * 70)
    
    url = "https://example.com/search?q=test&lang=en&page=1"
    features = extract_url_features(url)
    
    assert features['num_query_params'] >= 3, "Should detect query parameters"
    assert features['query_length'] > 0, "Should have query length"
    assert features['num_question_marks'] == 1, "Should have one question mark"
    assert features['num_ampersands'] >= 2, "Should have ampersands"
    assert features['num_equal_signs'] >= 3, "Should have equal signs"
    
    print(f"✓ URL: {url}")
    print(f"✓ Query Params: {features['num_query_params']}")
    print(f"✓ Query Length: {features['query_length']}")
    print(f"✓ Ampersands: {features['num_ampersands']}")
    print("✓ PASS")


def test_invalid_url():
    """Test handling of invalid URL."""
    print("\n[TEST 7] Invalid URL")
    print("-" * 70)
    
    url = "not_a_valid_url_###"
    features = extract_url_features(url)
    
    # Should return default features without crashing
    assert features is not None, "Should return features dict"
    assert isinstance(features, dict), "Should return dictionary"
    assert len(features) > 0, "Should have features"
    assert all(isinstance(v, (int, float)) for v in features.values()), \
        "All values should be numeric"
    
    print(f"✓ URL: {url}")
    print(f"✓ Handled gracefully without crash")
    print(f"✓ Returned {len(features)} features")
    print("✓ PASS")


def test_empty_input():
    """Test handling of empty input."""
    print("\n[TEST 8] Empty Input")
    print("-" * 70)
    
    # Test empty string
    features = extract_url_features("")
    assert features is not None, "Should handle empty string"
    assert features['url_length'] == 0, "Length should be 0"
    
    # Test None
    features_none = extract_url_features(None)
    assert features_none is not None, "Should handle None"
    assert features_none['url_length'] == 0, "Length should be 0"
    
    print("✓ Empty string handled")
    print("✓ None handled")
    print("✓ PASS")


def test_encoded_characters():
    """Test URL with encoded characters."""
    print("\n[TEST 9] URL with Encoded Characters")
    print("-" * 70)
    
    url = "https://example.com/path?name=%20test%20%21"
    features = extract_url_features(url)
    
    assert features['num_encoded_chars'] > 0, "Should detect encoded characters"
    assert features['encoding_ratio'] > 0, "Should have encoding ratio"
    assert features['num_percent_symbols'] > 0, "Should count percent symbols"
    
    print(f"✓ URL: {url}")
    print(f"✓ Encoded Chars: {features['num_encoded_chars']}")
    print(f"✓ Encoding Ratio: {features['encoding_ratio']:.4f}")
    print("✓ PASS")


def test_suspicious_tld():
    """Test URL with suspicious TLD."""
    print("\n[TEST 10] URL with Suspicious TLD")
    print("-" * 70)
    
    url = "https://phishing-site.tk/login"
    features = extract_url_features(url)
    
    assert features['has_suspicious_tld'] == 1, "Should detect suspicious TLD"
    assert features['tld_length'] == 2, "TLD length should be 2"
    
    print(f"✓ URL: {url}")
    print(f"✓ Suspicious TLD: {features['has_suspicious_tld']}")
    print(f"✓ TLD Length: {features['tld_length']}")
    print("✓ PASS")


def test_url_shortener():
    """Test URL shortener detection."""
    print("\n[TEST 11] URL Shortener Detection")
    print("-" * 70)
    
    url = "https://bit.ly/abc123"
    features = extract_url_features(url)
    
    assert features['has_url_shortener'] == 1, "Should detect URL shortener"
    
    print(f"✓ URL: {url}")
    print(f"✓ URL Shortener: {features['has_url_shortener']}")
    print("✓ PASS")


def test_feature_consistency():
    """Test that feature extraction is consistent."""
    print("\n[TEST 12] Feature Consistency")
    print("-" * 70)
    
    url = "https://www.example.com/test"
    
    # Extract features multiple times
    features1 = extract_url_features(url)
    features2 = extract_url_features(url)
    features3 = extract_url_features(url)
    
    # Check consistency
    assert features1 == features2, "Features should be consistent"
    assert features2 == features3, "Features should be consistent"
    
    # Check feature names are consistent
    names1 = list(features1.keys())
    names2 = list(features2.keys())
    assert names1 == names2, "Feature names should be in same order"
    
    print(f"✓ URL: {url}")
    print(f"✓ Consistent across {3} extractions")
    print(f"✓ Feature count: {len(features1)}")
    print("✓ PASS")


def test_no_missing_values():
    """Test that no features have missing values."""
    print("\n[TEST 13] No Missing Values")
    print("-" * 70)
    
    test_urls = [
        "https://www.google.com",
        "http://test.com",
        "",
        "invalid",
        "192.168.1.1"
    ]
    
    for url in test_urls:
        features = extract_url_features(url)
        
        # Check no None values
        assert all(v is not None for v in features.values()), \
            f"Found None value for URL: {url}"
        
        # Check all numeric
        assert all(isinstance(v, (int, float)) for v in features.values()), \
            f"Found non-numeric value for URL: {url}"
    
    print(f"✓ Tested {len(test_urls)} URLs")
    print("✓ No missing values found")
    print("✓ All values are numeric")
    print("✓ PASS")


def test_entropy_calculation():
    """Test entropy calculation."""
    print("\n[TEST 14] Entropy Calculation")
    print("-" * 70)
    
    # Low entropy (repetitive)
    low_entropy = calculate_entropy("aaaaaaaaaa")
    
    # High entropy (random)
    high_entropy = calculate_entropy("aB3!xZ9@qW")
    
    assert low_entropy < high_entropy, "Random string should have higher entropy"
    assert low_entropy >= 0, "Entropy should be non-negative"
    assert high_entropy > 0, "Entropy should be positive for varied string"
    
    print(f"✓ Low entropy (repetitive): {low_entropy:.2f}")
    print(f"✓ High entropy (random): {high_entropy:.2f}")
    print("✓ PASS")


def test_ip_validation():
    """Test IP address validation."""
    print("\n[TEST 15] IP Address Validation")
    print("-" * 70)
    
    # Valid IPs
    assert is_valid_ip("192.168.1.1") == True, "Should recognize IPv4"
    assert is_valid_ip("8.8.8.8") == True, "Should recognize IPv4"
    assert is_valid_ip("2001:0db8:85a3:0000:0000:8a2e:0370:7334") == True, "Should recognize IPv6"
    
    # Invalid IPs
    assert is_valid_ip("example.com") == False, "Should reject domain"
    assert is_valid_ip("999.999.999.999") == False, "Should reject invalid IPv4"
    assert is_valid_ip("not_an_ip") == False, "Should reject text"
    
    print("✓ IPv4 validation works")
    print("✓ IPv6 validation works")
    print("✓ Invalid IP rejection works")
    print("✓ PASS")


def test_url_normalization():
    """Test URL normalization."""
    print("\n[TEST 16] URL Normalization")
    print("-" * 70)
    
    # URLs without scheme
    url1 = "example.com"
    normalized1 = normalize_url(url1)
    assert normalized1.startswith("http://"), "Should add http:// scheme"
    
    # URLs with scheme
    url2 = "https://example.com"
    normalized2 = normalize_url(url2)
    assert normalized2 == url2, "Should not modify valid URL"
    
    # Empty URL
    normalized3 = normalize_url("")
    assert normalized3 == "", "Should handle empty URL"
    
    print("✓ Scheme addition works")
    print("✓ Valid URL preservation works")
    print("✓ Empty URL handling works")
    print("✓ PASS")


def run_all_tests():
    """Run all test cases."""
    print("=" * 70)
    print("PhishGuard AI - Feature Extraction Test Suite")
    print("=" * 70)
    print("\nRunning 16 test cases...")
    print("=" * 70)
    
    test_functions = [
        test_normal_https_url,
        test_http_url,
        test_many_subdomains,
        test_ip_address_url,
        test_suspicious_keywords,
        test_query_parameters,
        test_invalid_url,
        test_empty_input,
        test_encoded_characters,
        test_suspicious_tld,
        test_url_shortener,
        test_feature_consistency,
        test_no_missing_values,
        test_entropy_calculation,
        test_ip_validation,
        test_url_normalization
    ]
    
    passed = 0
    failed = 0
    
    for test_func in test_functions:
        try:
            test_func()
            passed += 1
        except AssertionError as e:
            print(f"✗ FAIL: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ ERROR: {e}")
            failed += 1
    
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"Total Tests: {len(test_functions)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    
    if failed == 0:
        print("\n✓ ALL TESTS PASSED!")
        print("\nFeature extraction module is ready for production use.")
    else:
        print(f"\n✗ {failed} TEST(S) FAILED")
        print("\nPlease fix the issues before proceeding.")
    
    print("=" * 70)
    
    # Print feature info
    print("\nFEATURE INFORMATION")
    print("=" * 70)
    feature_names = get_feature_names()
    print(f"Total features extracted: {len(feature_names)}")
    print("\nFeature Names:")
    for i, name in enumerate(feature_names, 1):
        print(f"{i:2d}. {name}")
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
