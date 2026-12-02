"""Additional M62 whole-document gates; historical hygiene stays unchanged."""
from __future__ import annotations
import ipaddress
import re
from urllib.parse import parse_qsl, unquote, urlsplit
from scripts.prepare_m60_corpus import quality_reason

GENRES = ("Narrative", "Education", "Explanatory", "Dialogue-like CLM", "Encyclopedic", "Code", "Unknown/unclassified")

def url_reason(value):
    try:
        u = urlsplit(value)
        if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password:
            return "invalid_or_private_original_URL"
        host = u.hostname.lower().rstrip(".")
        if host == "localhost" or host.endswith((".local", ".internal")):
            return "private_original_URL"
        try:
            if not ipaddress.ip_address(host).is_global: return "private_original_URL"
        except ValueError: pass
        if re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", unquote(value)):
            return "URL_email"
        for key, _ in parse_qsl(u.query, keep_blank_values=True):
            if re.search(r"(?i)(^|[_-])(password|passwd|secret|access.?token|api.?key|authorization|session.?id)([_-]|$)", key):
                return "URL_credential_parameter"
    except ValueError:
        return "invalid_original_URL"
    return None

def whole_document_reason(text, domain, *, original_url=None):
    if not isinstance(text, str): return "document_missing_text"
    if not 300 <= len(text.encode("utf-8")) <= 262144: return "document_byte_cap_or_minimum"
    if original_url:
        reason = url_reason(original_url)
        if reason: return reason
    reason = quality_reason(text, domain)
    if reason: return reason
    if domain == "ru":
        # Historical hygiene missed compact Russian phone numbers and short
        # local numbers explicitly introduced as contact details. Values are
        # never returned or logged. Broad rejection favors privacy over recall.
        if re.search(r"(?<!\d)[78]\d{10}(?!\d)", text):
            return "compact_RU_phone"
        if re.search(r"(?i)телефон[^\n\d]{0,35}(?<!\d)\d{2}[- ]\d{2}[- ]\d{2}(?!\d)", text):
            return "local_contact_phone"
    return None

def genre_from_historical(value, domain):
    if domain == "code": return "Code"
    mapping = {"narrative":"Narrative", "human_fiction":"Narrative", "encyclopedic":"Encyclopedic",
               "cached_new_wikipedia":"Encyclopedic", "education_technical":"Education",
               "historical_education_science":"Education", "structured_dialogue_clm":"Dialogue-like CLM",
               "historical_literary_drama":"Dialogue-like CLM"}
    return value if value in GENRES else mapping.get(value, "Unknown/unclassified")
