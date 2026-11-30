"""Conservative document name/number validation; no name registry or LLM call."""
from __future__ import annotations
import re
import unicodedata

_TYPES = r'luật|nghị định|thông tư|nghị quyết|quyết định|pháp lệnh'


def _clean(value):
    return ' '.join(re.sub(r'[^\w\s]', ' ', unicodedata.normalize('NFC', str(value or '')).casefold()).split())


def document_title_matches(name: str, title: str, number: str, document_type: str = '') -> bool:
    if not name or not title:
        return False
    # Official metadata pages may use "Luật số ... của Quốc hội: Luật ...".
    # Strip the boilerplate only when it includes the exact document identity.
    if ':' in title:
        prefix, suffix = title.split(':', 1)
        if str(number).casefold() in prefix.casefold() and suffix.strip():
            title = suffix
    year = str(number).split('/')[1] if len(str(number).split('/')) >= 3 else ''
    def parts(value):
        value = re.sub(re.escape(number), '', str(value), flags=re.I) if number else str(value)
        text = _clean(value)
        text = re.sub(r'\bsố\s*$', '', text).strip()
        typ = re.match(rf'^({_TYPES})\b', text)
        typ = typ[0] if typ else ''
        text = text[len(typ):].strip() if typ else text
        text = re.sub(r'^số\s+', '', text).strip()
        if typ and text.startswith(typ+' '):
            text=text[len(typ):].strip()
        if year and text.endswith(' '+year):
            text = text[:-5].strip()
            if text.endswith(' năm'):
                text = text[:-4].strip()
        return typ, text
    ntype, nbody = parts(name)
    ttype, tbody = parts(title)
    ttype = ttype or _clean(document_type)
    if ntype and ttype and ntype != ttype:
        return False
    return bool(nbody and nbody == tbody)


def is_number_only(name: str, number: str) -> bool:
    # A bare number or a generic document-type label plus number is not a title.
    if not number or number.casefold() not in str(name).casefold():
        return False
    rest = re.sub(re.escape(number), '', str(name), flags=re.I)
    return bool(re.fullmatch(rf'\s*(?:(?:{_TYPES})\s*)?(?:số\s*)?', _clean(rest)))


def row_value(row: dict, *names: str) -> str:
    metadata = row.get('metadata') or {}
    return next((str(value).strip() for name in names for value in (row.get(name), metadata.get(name)) if value is not None and str(value).strip()), '')


def scope_key(row: dict) -> tuple[str, str, str, str]:
    return tuple(row_value(row, *names).casefold() for names in (('document_number','so_hieu'),('article','dieu'),('clause','khoan'),('point','diem')))


def scopes_overlap(a: tuple, b: tuple) -> bool:
    return bool(a[0] and a[0] == b[0] and all(not x or not y or x == y for x,y in zip(a[1:],b[1:])))


def legal_text(row: dict) -> bool:
    from .WebSearchAgent import legal_source_domain

    ext = row.get('legal_extraction') or {}
    return bool(row.get('admissibility_status') == 'admissible' and row.get('primary_eligible')
                and row.get('full_text_fetched') and ext.get('source_document_identity_verified')
                and legal_source_domain(str(row.get('url') or ''), allow_files=True)
                and re.fullmatch(r'[0-9a-fA-F]{64}', str(row.get('source_sha256') or '')))


def official_text(row: dict) -> bool:
    from .WebSearchAgent import OFFICIAL_DOMAINS, legal_source_domain

    return legal_text(row) and legal_source_domain(str(row.get('url') or ''), allow_files=True) in OFFICIAL_DOMAINS
