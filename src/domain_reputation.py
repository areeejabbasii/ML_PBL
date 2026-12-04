"""Optional VirusTotal domain reputation lookup.

Only the parsed hostname is submitted. The URL path, query, and fragment are
never sent. A lookup is performed only when the caller explicitly requests it.
"""

import json
import ipaddress
import os
from typing import Any, Dict
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

from feature_extraction import normalize_url


class ReputationLookupError(RuntimeError):
    """Raised when the reputation provider cannot return a usable response."""


def extract_hostname(url: str) -> str:
    """Return a normalized hostname without path, query, or fragment."""
    if not isinstance(url, str) or not url.strip():
        return ''
    try:
        hostname = (urlparse(normalize_url(url.strip())).hostname or '').lower()
        if not hostname or any(character.isspace() for character in hostname):
            return ''
        try:
            return ipaddress.ip_address(hostname).compressed
        except ValueError:
            return hostname.encode('idna').decode('ascii')
    except (UnicodeError, ValueError):
        return ''


def lookup_virustotal_domain(
    hostname: str,
    api_key: str = '',
    timeout: float = 8.0,
) -> Dict[str, Any]:
    """Look up one hostname in VirusTotal; never submit a full URL."""
    domain = hostname.strip().lower()
    if not domain:
        return {'status': 'unavailable', 'message': 'No hostname could be parsed.'}

    key = api_key or os.environ.get('PHISHGUARD_VT_API_KEY', '')
    if not key:
        return {
            'status': 'not_configured',
            'message': 'Set PHISHGUARD_VT_API_KEY to enable VirusTotal lookups.',
        }

    try:
        ipaddress.ip_address(domain)
        resource = 'ip_addresses/' + quote(domain, safe=':')
    except ValueError:
        resource = 'domains/' + quote(domain, safe='.-')
    endpoint = 'https://www.virustotal.com/api/v3/' + resource
    request = Request(endpoint, headers={'x-apikey': key, 'Accept': 'application/json'})
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode('utf-8'))
    except HTTPError as error:
        if error.code == 404:
            return {'status': 'no_record', 'message': 'VirusTotal has no domain record.'}
        if error.code in (401, 403):
            return {'status': 'configuration_error', 'message': 'VirusTotal rejected the configured API key.'}
        if error.code == 429:
            return {'status': 'rate_limited', 'message': 'VirusTotal rate limit reached; try again later.'}
        raise ReputationLookupError(f'VirusTotal request failed with HTTP {error.code}.') from error
    except URLError as error:
        raise ReputationLookupError('Could not connect to VirusTotal.') from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReputationLookupError('VirusTotal returned an invalid response.') from error

    try:
        stats = payload['data']['attributes']['last_analysis_stats']
        malicious = int(stats.get('malicious', 0))
        suspicious = int(stats.get('suspicious', 0))
        harmless = int(stats.get('harmless', 0))
        undetected = int(stats.get('undetected', 0))
    except (KeyError, TypeError, ValueError) as error:
        raise ReputationLookupError('VirusTotal response is missing analysis statistics.') from error

    status = 'flagged' if malicious or suspicious else 'no_detections'
    return {
        'status': status,
        'malicious': malicious,
        'suspicious': suspicious,
        'harmless': harmless,
        'undetected': undetected,
        'message': (
            'VirusTotal reports malicious or suspicious detections.'
            if status == 'flagged'
            else 'VirusTotal reports no malicious detections; this does not prove the domain is safe.'
        ),
    }
