"""Conservative, quote-backed extraction from full official legal text."""
from __future__ import annotations

import re
import hashlib
import json
from datetime import date
from html import unescape
from html.parser import HTMLParser
from typing import Any
from .LegalIdentity import scope_key, official_text
from .WebQueryBuilder import day_key


_DOC_RE = re.compile(
    r"\b\d{1,5}/\d{4}/(?:NĐ-CP|NĐ|QH\d+|TT-[A-Z0-9-]+|UBTVQH\d+)\b",
    re.IGNORECASE,
)
_ARTICLE_RE = re.compile(r"(?m)^[ \t]*Điều[ \t]+(\d+[a-z]?)[ \t]*(?:[.\-–:]|(?=\n|$))", re.IGNORECASE)
_EFFECTIVE_RE = re.compile(
    r"(?P<quote>.{0,140}(?:có hiệu lực|có hiệu lực thi hành|được thi hành|áp dụng)"
    r"(?: kể từ| từ)?(?: ngày)?\s+"
    r"(?P<day>\d{1,2})\s+tháng\s+(?P<month>\d{1,2})\s+năm\s+(?P<year>\d{4})[^\n.]*[.]?)",
    re.IGNORECASE,
)
_NUMERIC_EFFECTIVE_RE = re.compile(
    r"(?P<quote>.{0,140}(?:có hiệu lực|có hiệu lực thi hành|được thi hành|áp dụng)"
    r"(?: kể từ| từ)?(?: ngày)?\s+"
    r"(?P<day>\d{1,2})\s*[/\-–—]\s*(?P<month>\d{1,2})\s*[/\-–—]\s*(?P<year>\d{4})[^\n.]*[.]?)",
    re.IGNORECASE,
)
_EFFECTIVE_UNPARSED_RE = re.compile(
    r"(?P<quote>.{0,140}(?:có hiệu lực|có hiệu lực thi hành|được thi hành|áp dụng)"
    r"[^\n.]{0,180}(?:sau|kể từ ngày ký|ngày ký)[^\n.]*[.]?)",
    re.IGNORECASE,
)
_PUBLICATION_RE = re.compile(
    r"(?:ngày\s+ban hành\s*[:：]?|ban hành\s+ngày)\s*"
    r"(?P<day>\d{1,2})\s+tháng\s+(?P<month>\d{1,2})\s+năm\s+(?P<year>\d{4})",
    re.IGNORECASE,
)


class _TextExtractor(HTMLParser):
    _BLOCKS = {"p", "div", "br", "li", "tr", "td", "th", "h1", "h2", "h3", "h4", "section"}
    _SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "aside"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self.skip_depth += 1
        elif not self.skip_depth and tag in self._BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self.skip_depth:
            self.skip_depth -= 1
        elif not self.skip_depth and tag in self._BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)


def html_to_text(raw: str) -> str:
    parser = _TextExtractor()
    parser.feed(raw or "")
    visible = "".join(parser.parts)

    script_text: list[str] = []
    legal_metadata = []
    def objects(obj):
        if isinstance(obj,dict):
            yield obj
            for value in obj.values(): yield from objects(value)
        elif isinstance(obj,list):
            for value in obj: yield from objects(value)
    for match in re.finditer(r"<script\b[^>]*>(.*?)</script>", raw or "", re.I | re.S):
        script=unescape(match.group(1))
        if not script.strip(): continue
        try:
            payload=json.loads(script)
        except (ValueError,TypeError):
            payload=None
        if payload is not None:
            for obj in objects(payload):
                typ=obj.get('@type');types=typ if isinstance(typ,list) else [typ]
                ident=obj.get('legislationIdentifier')
                if not any(str(t).rsplit('/',1)[-1]=='Legislation' for t in types) or not isinstance(ident,str) or not _DOC_RE.fullmatch(ident.strip()):
                    continue
                fields={k:v for k,v in obj.items() if k in {'legislationIdentifier','legislationLegalForce','legislationDateOfEntryIntoForce','legislationDate'} and isinstance(v,str)}
                legal_metadata.append((ident.casefold(),fields))
        # Preserve only explicitly marked legal provision HTML from escaped
        # script payloads. Arbitrary JavaScript is not legal source text.
        decoded=re.sub(r"\\u([0-9a-fA-F]{4})",lambda m:chr(int(m[1],16)),script)
        for tag in re.finditer(r'<(?:p|div)\b[^>]*class=["\']?[^>]*\bprov-(?:article|clause|point)\b[^>]*>(.*?)</(?:p|div)>',decoded,re.I|re.S):
            body=unescape(re.sub(r'<[^>]+>',' ',tag[1])).strip()
            if body and body not in visible: script_text.append(body)
    # Never flatten metadata from different legislative documents into one
    # status/date claim. Preserve all legal fields only for one identity.
    if legal_metadata and len({ident for ident,_ in legal_metadata})==1:
        for _,fields in legal_metadata:
            script_text.extend(f'{json.dumps(k)}: {json.dumps(v,ensure_ascii=False)}' for k,v in fields.items())

    combined = visible + "\n" + "\n".join(script_text)
    # Strip any leftover/escaped HTML tags & repetitive graph/noise markers
    combined = re.sub(r"<[^>]+>", " ", combined)
    combined = re.sub(r"(?im)^\s*(?:AMENDS|GUIDES|MIXED)\s*$", "", combined)
    combined = re.sub(r"[ \t]+", " ", combined)
    combined = re.sub(r"\n{3,}", "\n\n", combined)
    return combined.strip()


def _effective_date(text: str) -> tuple[str, str, str]:
    """Trả ngày ISO, excerpt và trạng thái extraction."""
    json_ld_match = re.search(
        r'"legislationDateOfEntryIntoForce"\s*:\s*"(\d{4})-(\d{2})-(\d{2})', text or "", re.I
    )
    if json_ld_match:
        try:
            value = date(
                int(json_ld_match.group(1)), int(json_ld_match.group(2)), int(json_ld_match.group(3))
            ).isoformat()
            start = max(0, json_ld_match.start() - 100)
            return value, (text or "")[start:json_ld_match.end() + 100].strip(), "EXTRACTED"
        except ValueError:
            pass
    metadata_date = re.search(r"(?im)^\s*Ngày\s+(?:có\s+)?hiệu lực\s*[:：]?\s*(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})\s*$", text or "")
    if metadata_date:
        try:
            return date(int(metadata_date[3]), int(metadata_date[2]), int(metadata_date[1])).isoformat(), metadata_date[0].strip(), "EXTRACTED"
        except ValueError:
            pass
    for pattern in (_EFFECTIVE_RE, _NUMERIC_EFFECTIVE_RE):
        match = pattern.search(text or "")
        if not match:
            continue
        try:
            value = date(
                int(match.group("year")), int(match.group("month")), int(match.group("day"))
            ).isoformat()
        except ValueError:
            return "", match.group("quote").strip(), "MENTIONED_UNPARSED"
        return value, match.group("quote").strip(), "EXTRACTED"
    unparsed = _EFFECTIVE_UNPARSED_RE.search(text or "")
    if unparsed:
        return "", unparsed.group("quote").strip(), "MENTIONED_UNPARSED"
    return "", "", "NOT_FOUND"


# Match affirmative document/provision entry-into-force clauses separately from
# dates mentioned in a narrative, amendment quotation or historical recital.
_ENTRY_DATE = r"(?:\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+\d{4}|\d{1,2}[/–—-]\d{1,2}[/–—-]\d{4}|\d{4}-\d{2}-\d{2})"
_ACT = r"(?:Luật|Nghị định|Thông tư|Nghị quyết|Quyết định|Pháp lệnh|Văn bản)"
_ENTRY = re.compile(rf"(?im)^\s*(?:Điều\s+\d+[a-z]?\.\s*|\d+\.\s*)?{_ACT}\s+này\s+có hiệu lực(?: thi hành)?(?: kể từ| từ)?(?: ngày)?\s+(?P<day>{_ENTRY_DATE})(?P<tail>[^\n]*)$")
_SPECIAL_ENTRY = re.compile(rf"(?im)^\s*(?:\d+\.\s*)?(?:khoản\s+(?P<clause>\d+[a-z]?)\s+)?Điều\s+(?P<article>\d+[a-z]?)\s+của\s+{_ACT}\s+này\s+có hiệu lực(?: thi hành)?(?: kể từ| từ)?(?: ngày)?\s+(?P<day>{_ENTRY_DATE})\s*\.?\s*$")


def _legal_day(value: str) -> str:
    from .WebQueryBuilder import day_key
    value = re.sub(r"\s+tháng\s+|\s+năm\s+", "/", value.strip(), flags=re.I)
    value = value.replace("–", "/").replace("—", "/")
    if re.fullmatch(r"\d{1,2}-\d{1,2}-\d{4}", value):
        value = value.replace("-", "/")
    return day_key(value)


def entry_date_evidence(text: str, document_number: str = "") -> dict[str, Any]:
    """Return affirmative general date and scoped exceptions; ambiguity is explicit.

    A general date must not be used for every operation when a special date or
    transition clause is present. Do not interpret dates in quoted provisions.
    """
    # Restrict to unquoted lines. Legal amendments often include quoted new text.
    clean = re.sub(r'“[^”]*”|"[^"\n]*"', lambda m: "\n" * m[0].count("\n"), text)
    general = []
    number_year = re.search(r"/(\d{4})/", document_number)
    def metadata_ok(day):
        return bool(day and (not number_year or int(day[:4]) >= int(number_year[1])))
    for m in _ENTRY.finditer(clean):
        d = _legal_day(m['day'])
        q = m[0].strip()
        if d and q in text:
            general.append((d, q))
    for m in re.finditer(r"(?im)^[ \t]*(?:[-–][ \t]*)?(?:Ngày[ \t]+(?:có[ \t]+)?)?hiệu lực[ \t]*[:：]?[ \t\n]*(\d{1,2}[/\-]\d{1,2}[/\-]\d{4})[ \t]*$", text):
        d = _legal_day(m[1])
        if metadata_ok(d):
            general.append((d,m[0].strip()))
    for m in re.finditer(r'"legislationDateOfEntryIntoForce"\s*:\s*"(\d{4}-\d{2}-\d{2})[^"\n]*"',text,re.I):
        d = _legal_day(m[1])
        if metadata_ok(d):
            general.append((d,m[0]))
    specials = []
    for m in _SPECIAL_ENTRY.finditer(clean):
        d = _legal_day(m['day']); q=m[0].strip()
        if d and q in text:
            specials.append({'article':m['article'].casefold(),'clause':(m['clause'] or '').casefold(),'effective_date':d,'quote':q})
    days = {d for d,_ in general}
    general_day = next(iter(days)) if len(days)==1 else ''
    # Detect exceptions/other dates in operative effective-date statements. A
    # complex exception is deliberately not resolved by guessing its scope.
    date_lines = [line.strip() for line in clean.splitlines() if re.search(r'(?i)có hiệu lực|áp dụng từ|được thi hành',line) and re.search(_ENTRY_DATE,line,re.I)]
    # Recognize only lines already positively parsed, not arbitrary date mentions.
    known = [q for _,q in general]+[e['quote'] for e in specials]
    unparsed = [line for line in date_lines if not any(line == q or line in q for q in known)]
    general_complex = any(re.search(r'(?i)trừ|ngoại lệ|riêng|chuyển tiếp|không áp dụng|đến hết|nếu|khi có|với điều kiện|sau khi',q) for _,q in general)
    return {'effective_date':general_day,'quote':next((q for d,q in general if d==general_day),''),
            'exceptions':specials,'ambiguous':bool(len(days)>1 or unparsed or general_complex),
            'has_transition':bool(re.search(r'(?im)^\s*Điều\s+\d+[a-z]?\.\s*(?:Điều khoản|Quy định) chuyển tiếp',text)),
            'date_lines':date_lines}


def relation_entry_date(entry: dict, source_article: str, source_clause: str = "") -> tuple[str,str]:
    if entry.get('ambiguous'):
        return '', ''
    all_scoped = [e for e in entry.get('exceptions',[]) if e['article']==str(source_article).casefold()]
    if any(e.get('clause') for e in all_scoped) and not source_clause:
        return '', ''
    scoped=[e for e in all_scoped if not e.get('clause') or e['clause']==str(source_clause).casefold()]
    if scoped:
        if len({e['effective_date'] for e in scoped})!=1:
            return '', ''
        return scoped[0]['effective_date'], scoped[0]['quote']
    return entry.get('effective_date',''), entry.get('quote','')


def _publication_date(text: str) -> str:
    match = _PUBLICATION_RE.search(text or "")
    if not match:
        return ""
    try:
        return date(int(match.group("year")), int(match.group("month")),
                    int(match.group("day"))).isoformat()
    except ValueError:
        return ""


def _mask_quotes(text: str) -> str:
    return re.sub(r'“[^”]*”|"[^"\n]*"', lambda m: ''.join('\n' if c=='\n' else ' ' for c in m[0]),text)


def _article_sections(text: str) -> list[tuple[str, str]]:
    matches = list(_ARTICLE_RE.finditer(_mask_quotes(text or "")))
    if not matches:
        return [("", text or "")]
    sections = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections.append((match.group(1), text[match.start():end].strip()))
    return sections


def _repealed_provisions(section: str, document_number: str) -> list[dict[str, str]]:
    """Extract explicit article/clause repeal lists from a full-text section."""
    provisions: list[dict[str, str]] = []
    bãi_match = re.search(r"bãi bỏ\s+(.{0,600}?)(?:[.;]\s|$)", section, re.I)
    if not bãi_match:
        return provisions

    # A compound point list (e.g. điểm a, b khoản...) is not a whole
    # clause repeal. Leave it unverified rather than silently widening it.
    if re.search(r"(?i)điểm\s+[a-zđ]\s*[,;]", bãi_match.group(1)):
        return provisions
    clause_prefix = re.match(r"\s*Điều\s+(\d+[a-z]?)", bãi_match.group(1), re.I)
    if clause_prefix:
        article = clause_prefix.group(1)
        quote = clause_prefix.group(0).strip()
        provisions.append({
            "document_number": document_number,
            "article": article,
            "clause": "",
            "scope": "article_repealed",
            "quote": quote,
        })

    for match in re.finditer(
        r"(?:điểm\s+([a-zđ])\s+)?(?:khoản\s+(\d+[a-z]?)\s+)?Điều\s+(\d+[a-z]?)",
        bãi_match.group(1),
        re.I,
    ):
        point = match.group(1) or ""
        clause = match.group(2) or ""
        article = match.group(3)
        if point and not clause:
            continue
        provisions.append({
            "document_number": document_number,
            "article": article,
            "clause": clause,
            "point": point,
            "scope": "point_repealed" if point else "clause_repealed" if clause else "article_repealed",
            "quote": match.group(0).strip(),
        })

    seen: set[tuple[str, ...]] = set()
    unique: list[dict[str, str]] = []
    for provision in provisions:
        key = (provision["article"], provision["clause"], provision.get("point", ""))
        if key not in seen:
            seen.add(key)
            unique.append(provision)
    return unique


def extract_legal_evidence(
    text: str,
    *,
    title: str,
    url: str,
    official: bool,
    full_text: bool,
) -> dict[str, Any]:
    """Extract candidates; mark a relation verified only from exact full-text quotes."""
    text = re.sub(r"\r\n?", "\n", text or "")
    all_numbers = list(dict.fromkeys(_DOC_RE.findall(text)))
    title_numbers = list(dict.fromkeys(_DOC_RE.findall(title or "")))
    direct_title = bool(re.match(r"(?i)^\s*(?:toàn văn\s*[:–-]?\s*)?(?:luật|nghị định|thông tư|nghị quyết|quyết định|pháp lệnh|\d{1,5}/\d{4}/)", title or ""))
    own_number = title_numbers[0] if title_numbers and (len(title_numbers) == 1 or direct_title) else (
        all_numbers[0] if len(all_numbers) == 1 else ""
    )
    effective_date, effective_quote, effective_date_status = _effective_date(text)
    entry = entry_date_evidence(text, own_number)
    if entry['effective_date']:
        effective_date, effective_quote, effective_date_status = entry['effective_date'], entry['quote'], 'EXTRACTED'
    publication_date = _publication_date(text)
    publication_quote = ""
    publication_match = _PUBLICATION_RE.search(text)
    if publication_date and publication_match:
        publication_quote = publication_match[0].strip()
    else:
        publication_match = re.search(r"(?im)^\s*Ngày ban hành\s*[:：]?\s*(\d{1,2})[/\-](\d{1,2})[/\-](\d{4})\s*$", text)
        if publication_match:
            try:
                publication_date = date(int(publication_match[3]), int(publication_match[2]), int(publication_match[1])).isoformat()
                publication_quote = publication_match[0].strip()
            except ValueError:
                pass
    if not publication_date:
        ld = re.search(r'"legislationDate"\s*:\s*"(\d{4}-\d{2}-\d{2})[^"\n]*"', text)
        if ld:
            publication_date = _legal_day(ld[1])
            publication_quote = ld[0] if publication_date else ""
    # Metadata placeholders pre-dating the identified instrument cannot prove
    # entry into force. Prefer affirmative operative text; do not manufacture a date.
    number_year = re.search(r"/([0-9]{4})/", own_number or "")
    def plausible_metadata(day, quote):
        if not day:
            return False
        is_metadata = 'legislationDateOfEntryIntoForce' in quote or bool(re.match(r'(?i)^\s*(?:[-–]\s*)?(?:Ngày\s+(?:có\s+)?)?hiệu lực', quote))
        return not is_metadata or not number_year or int(day[:4]) >= int(number_year[1])
    if effective_date and not plausible_metadata(effective_date, effective_quote):
        effective_date, effective_quote, effective_date_status = '', '', 'MENTIONED_UNPARSED'
    if entry.get('effective_date') and not plausible_metadata(entry['effective_date'], entry.get('quote') or ''):
        entry = dict(entry, effective_date='', quote='', ambiguous=True)
    status_values = {"inforce": "in_force", "in_force": "in_force", "in force": "in_force",
                     "currentlyinforce": "in_force", "partiallyinforce": "partially_in_force",
                     "notinforce": "not_in_force", "not_in_force": "not_in_force"}
    status_quotes = []
    for match in re.finditer(r'"legislationLegalForce"\s*:\s*"([^"]+)"', text, re.I):
        value = status_values.get(match.group(1).strip().casefold().rsplit("/", 1)[-1])
        if value:
            status_quotes.append((value, match.group(0)))
    labels = {"còn hiệu lực": "in_force", "hết hiệu lực một phần": "partially_in_force",
              "hết hiệu lực toàn bộ": "not_in_force", "chưa có hiệu lực": "not_yet_in_force"}
    for match in re.finditer(r"(?im)^\s*(?:tình trạng hiệu lực|hiệu lực)\s*[:：]?\s*(còn hiệu lực|hết hiệu lực một phần|hết hiệu lực toàn bộ|chưa có hiệu lực)\s*$", text):
        status_quotes.append((labels[match.group(1).casefold()], match.group(0).strip()))
    unique_status = {value for value, _ in status_quotes}
    document_effective_status = next(iter(unique_status)) if len(unique_status) == 1 else None
    document_status_excerpt = next((quote for value, quote in status_quotes if value == document_effective_status), None)
    # Identity of the actual document must be explicit in the title and body.
    legal_title = bool(re.match(r"(?i)^\s*(?:toàn văn\s*[:–-]?\s*)?(?:luật|nghị định|thông tư|nghị quyết|quyết định|pháp lệnh|\d{1,5}/\d{4}/)", title or ""))
    number_pattern = re.escape(own_number) if own_number else r'(?!)'
    header_match = re.search(rf'(?im)^\s*(?:(?:luật|nghị định|thông tư|nghị quyết|quyết định|pháp lệnh)\s+)?(?:(?:số(?: hiệu| ký hiệu)?|ký hiệu)[ \t]*[:：]?[ \t\n]*)?{number_pattern}[ \t]*$',text) or re.search(rf'(?i)"legislationIdentifier"\s*:\s*"{number_pattern}"',text)
    header_identity = bool(header_match)
    noise_title = bool(re.search(r'(?i)dự thảo|lấy ý kiến|danh sách văn bản|mục lục|tin tức|hỏi đáp|có gì mới|\?',title or ''))
    document_identity_verified = bool(full_text and legal_title and not noise_title and title_numbers and title_numbers[0].casefold() == own_number.casefold() and own_number.casefold() in text.casefold() and header_identity)
    status_identity_verified = bool(official and document_identity_verified and document_status_excerpt)
    entry_quote_verified = bool(official and document_identity_verified and entry["effective_date"] and entry["quote"] and not entry["ambiguous"])
    relations: list[dict[str, Any]] = []

    # Interpret only affirmative legal operations in their local structural
    # scope. Inheritance is restricted to an explicit numbered article group;
    # never infer the target of a generic mention or a reference in new text.
    action_re=re.compile(r'(?i)^(sửa đổi(?:\s*,?\s*bổ sung)?|bổ sung|bãi bỏ|thay thế)\s+')
    coord_re=re.compile(r'(?i)^(?:toàn bộ\s+)?(?:(?:điểm\s+([a-zđ])\s+)?khoản\s+(\d+[a-z]?)\s+)?Điều\s+(\d+[a-z]?)\b')
    child_re=re.compile(r'(?i)^(?:điểm\s+([a-zđ])\s+)?khoản\s+(\d+[a-z]?)\b')
    add_re=re.compile(r'(?i)^khoản\s+(\d+[a-z]?)\s+vào\s+(?:sau|trước)\s+khoản\s+\d+[a-z]?\s+Điều\s+(\d+[a-z]?)\b')
    word_re=re.compile(r'(?i)\b(?:sửa đổi|bổ sung|bãi bỏ|thay thế|hướng dẫn thi hành)\b')
    for source_article, section in _article_sections(text):
        masked=_mask_quotes(section)
        if not word_re.search(masked): continue
        targets=[n for n in dict.fromkeys(_DOC_RE.findall(masked)) if n.casefold()!=own_number.casefold()]
        if not targets: continue
        lines=list(re.finditer(r'(?m)^[^\n]+',masked))
        heading=lines[0][0] if lines else ''
        bound_target=targets[0] if len(targets)==1 and targets[0] in heading and word_re.search(heading) else ''
        operations=[]; group_article='';group_clause=''
        for idx,line in enumerate(lines):
            raw_line=line[0];prefix=re.match(r'(?i)^[ \t]*(?:Điều\s+\d+[a-z]?\s*[.:]\s*)?(?:(\d+[a-z]?)\.\s*|([a-zđ])\)\s*)?',raw_line)
            offset=prefix.end();body=raw_line[offset:].strip();offset+=len(raw_line[offset:])-len(raw_line[offset:].lstrip())
            if prefix[1]: group_article='';group_clause=prefix[1]
            action=action_re.match(body)
            if not action: continue
            rest=body[action.end():];action_name=action[1].casefold()
            # An explicit group heading establishes the target Article for its
            # lettered child operations only.
            group=re.match(r'(?i)(?:một số\s+)?(?:các\s+)?khoản\s+(?:của\s+)?Điều\s+(\d+[a-z]?)\s+như sau\s*:',rest)
            if group and prefix[1] and bound_target:
                group_article=group[1];continue
            target=targets[0] if len(targets)==1 and (targets[0] in body or bound_target) else ''
            if not target: continue
            if re.search(r'(?i)\b(?:trừ trường hợp|không áp dụng|không bãi bỏ|dự thảo|đề nghị|nếu|dự kiến|có thể|sau khi)\b',rest): continue
            coords=[];m=coord_re.match(rest)
            if m: coords=[((m[1] or '').casefold(),m[2] or '',m[3],m.end())]
            elif action_name=='bổ sung' and (m:=add_re.match(rest)):
                coords=[('',m[1],m[2],m.end())]
            elif group_article and prefix[2] and (m:=child_re.match(rest)):
                coords=[((m[1] or '').casefold(),m[2],group_article,m.end())]
            if not coords: continue
            # Repeal lists can be parsed only when EVERY listed coordinate is
            # explicit (Điều, khoản Điều, điểm khoản Điều). No silent widening.
            pos=coords[0][3]
            if action_name=='bãi bỏ':
                while True:
                    sep=re.match(r'(?i)\s*(?:,|;|và)\s*',rest[pos:])
                    if not sep: break
                    nxt=coord_re.match(rest[pos+sep.end():])
                    if not nxt: coords=[];break
                    pos+=sep.end()+nxt.end();coords.append(((nxt[1] or '').casefold(),nxt[2] or '',nxt[3],pos))
            tail=rest[pos:]
            if not coords or re.match(r'(?i)^\s*[,;]|^\s*(?:và|hoặc|đến|trừ|điểm|khoản|Điều)\b',tail): continue
            # Require an operative phrase or explicit document link. Reject
            # ambiguous prose after the coordinate rather than extracting part.
            if not (target in tail or re.match(r'(?i)^\s*(?:như sau\s*:|\.\s*$|$|của\b|tại\b)',tail)):
                continue
            for point,clause,article,coord_end in coords:
                scope=('point' if point else 'clause' if clause else 'article')+'_'+('amended' if action_name.startswith('sửa đổi') else 'added' if action_name=='bổ sung' else 'repealed' if action_name=='bãi bỏ' else 'replaced')
                kind='REPEALS' if action_name=='bãi bỏ' else 'AMENDS'
                # Keep the operation's full affirmative clause, not just the
                # matching keyword. This retains target attribution and lists.
                quote=section[line.start()+offset:line.end()].strip()
                op={'document_number':target,'article':article,'clause':clause,'point':point,'scope':scope,'quote':quote}
                # A replacement is a new version only if the text is actually
                # quoted and starts at the exact target coordinate. Do not
                # fabricate replacement content for metadata-only edges.
                if len(coords)==1 and kind=='AMENDS' and re.search(r'(?i)như sau\s*:',tail):
                    span=section[line.start()+offset:]
                    # Restrict the payload to the first quote following the
                    # operation, and require the exact numbering marker.
                    new=re.match(r'(?is)[^\n]*?như sau\s*:\s*(?:“([^”]+)”|"([^"\n]+)")',span)
                    if new:
                        payload=(new[1] or new[2]).strip()
                        marker=(rf'(?i)^\s*(?:Điểm\s+)?{re.escape(point)}\)' if point else rf'(?i)^\s*(?:Khoản\s+)?{re.escape(clause)}\.' if clause else rf'(?i)^\s*Điều\s+{re.escape(article)}\s*[.]')
                        if re.match(marker,payload) and len(payload)<=12000 and payload in section:
                            op['replacement_text']=payload
                day,day_quote=relation_entry_date(entry,source_article,prefix[1] or group_clause)
                operations.append((kind,day,day_quote,prefix[1] or group_clause,op))
        relation_quote=section.strip()
        for target in targets:
            groups={}
            for kind,day,day_quote,source_clause,op in operations:
                if op['document_number']==target:
                    groups.setdefault((kind,day,day_quote,source_clause),[]).append(op)
            if not groups:
                kind='GUIDES' if re.search(r'(?i)hướng dẫn thi hành',masked) else 'MIXED'
                groups[(kind,'','','')]=[]
            for (kind,day,day_quote,source_clause),affected in groups.items():
                location=f'Điều {source_article}' if source_article else 'unknown'
                if source_clause: location=f'Khoản {source_clause} '+location
                rel={'relation_type':kind,'from_document':own_number,'to_document':target,'source_location':location,'quote':relation_quote[:6000],'affected_provisions':affected,'status':'candidate'}
                complete=bool(official and document_identity_verified and source_article and day and day_quote and len(targets)==1 and affected and len(relation_quote)<=6000 and target in relation_quote and all(p['quote'] in relation_quote for p in affected) and day_quote in text and not re.search(r'(?i)điểm\s+[a-zđ]\s*(?:[,;]|và\b|hoặc\b)',masked))
                if complete:
                    rel['status']='verified'
                    rel['verified_relationship']={'verified':True,'relation_type':kind,'from_document':own_number,'to_document':target,'effective_date':day,'relationship_checked':True,'affected_provisions':affected,'source':{'official':True,'url':url,'citation':location,'excerpt':relation_quote,'effective_date_excerpt':day_quote,'identity_excerpt':header_match[0].strip(),'source_sha256':hashlib.sha256(text.encode('utf-8')).hexdigest()}}
                relations.append(rel)

    if document_identity_verified and entry_quote_verified:
        # Whole-document operations are distinct from repeal of a provision or
        # repeal of a phrase. Accept only an affirmative operative statement
        # explicitly linking its date to the act's entry into force.
        for article, section in _article_sections(text):
            if not article:
                continue
            for line in _mask_quotes(section).splitlines():
                clean = re.sub(r'^\s*\d+\.\s*','',line).strip()
                if not clean or re.search(r'(?i)\b(?:không|trừ|nếu|dự thảo|đề xuất|có thể|một phần|khoản|điểm|cụm từ)\b',clean):
                    continue
                nums=list(dict.fromkeys(n for n in _DOC_RE.findall(clean) if n.casefold()!=own_number.casefold()))
                if not nums:
                    continue
                positive_replacement = bool(re.match(rf'(?i)^{_ACT}\s+này\s+thay thế\s+{_ACT}\b',clean))
                termination = bool(re.match(rf'(?i)^{_ACT}\s+(?:số\s+)?\d',clean) and re.search(rf'(?i)hết hiệu lực(?: thi hành)? kể từ ngày {_ACT} này có hiệu lực',clean))
                if not (positive_replacement or termination) or clean not in text:
                    continue
                for number in nums:
                    operation={'document_number':number,'article':'','clause':'','point':'','scope':'document_replaced' if positive_replacement else 'document_repealed','quote':clean}
                    action='REPLACES' if positive_replacement else 'REPEALS'
                    proof={'verified':True,'relation_type':action,'from_document':own_number,'to_document':number,'effective_date':entry['effective_date'],'relationship_checked':True,'affected_provisions':[operation],'source':{'official':True,'url':url,'citation':f'Điều {article}','excerpt':clean,'effective_date_excerpt':entry['quote'],'identity_excerpt':header_match[0].strip(),'source_sha256':hashlib.sha256(text.encode('utf-8')).hexdigest()}}
                    relations.append({'relation_type':action,'from_document':own_number,'to_document':number,'status':'verified','affected_provisions':[operation],'verified_relationship':proof,'quote':clean})
    return {
        "entry_date_evidence": entry,
        "source_document": own_number or None,
        "source_document_identity_verified": document_identity_verified,
        "source_document_identity_excerpt": header_match[0].strip() if document_identity_verified else None,
        "document_entry_date_verified": entry_quote_verified,
        "publication_date": publication_date or None,
        "publication_date_excerpt": publication_quote or None,
        "effective_date": effective_date or None,
        "effective_date_excerpt": effective_quote or None,
        "effective_date_status": effective_date_status,
        "extraction_status": (
            "COMPLETE" if effective_date_status == "EXTRACTED" and (own_number or publication_date)
            else "MENTIONED_UNPARSED" if effective_date_status == "MENTIONED_UNPARSED"
            else "PARTIAL" if (own_number or publication_date or relations)
            else "EMPTY"
        ),
        "document_effective_status": document_effective_status,
        "document_status_excerpt": document_status_excerpt,
        "document_status_identity_verified": status_identity_verified,
        "provision_effective_status": None,
        "relations": relations,
        "status": (
            "verified_relationship" if any(r["status"] == "verified" for r in relations)
            else "incomplete" if relations or effective_date else "not_found"
        ),
        "full_text": bool(full_text),
    }


def web_events(row: dict) -> list[dict]:
    """Only positively authenticated operation quotes; no inference from mentions."""
    if not official_text(row):
        return []
    extraction = row.get('legal_extraction') or {}
    text = str(row.get('source_text') or '')
    out = []
    for relation in extraction.get('relations') or []:
        p = relation.get('verified_relationship') or {}
        src = p.get('source') or {}
        day = day_key(p.get('effective_date'))
        if not (relation.get('status') == 'verified' and p.get('verified') is True and day
                and p.get('relationship_checked') is True and src.get('official') is True
                and src.get('url') == row.get('url') and src.get('source_sha256') == row.get('source_sha256')
                and str(p.get('from_document') or '').casefold() == str(extraction.get('source_document') or '').casefold()
                and all(src.get(k) and src[k] in text for k in ('excerpt','identity_excerpt','effective_date_excerpt'))):
            continue
        for affected in p.get('affected_provisions') or []:
            key = scope_key(affected)
            if not key[0] or key[0] != str(p.get('to_document') or '').casefold() or not affected.get('quote') or affected['quote'] not in src['excerpt']:
                continue
            out.append({'evidence_id':row['evidence_id'], 'source_document':p['from_document'],
                        'target':key, 'action':p['relation_type'], 'day':day, 'quote':affected['quote'],
                        'scope':affected.get('scope'), 'origin':'web',
                        'transition':bool(extraction.get('entry_date_evidence',{}).get('has_transition'))})
    return out


def internal_events(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        rel = row.get('relation') or {}
        kind = row.get('relation_type') or rel.get('relation_type')
        if kind not in {'AMENDS','REPEALS','REPLACES'} or rel.get('canonical_status') == 'unverified' or rel.get('direction')!='incoming':
            continue
        number = str(rel.get('to_document') or '').casefold()
        node = str(rel.get('to_id') or '')
        m = re.search(r'_D(\d+[a-z]?)(?:_K(\d+[a-z]?)(?:_P([a-zđ]))?)?$', node, re.I)
        if not number or not node:
            continue
        # Document-wide only when the actual canonical target is a document.
        if not m and node.casefold() not in {'doc_'+number, number.replace('/','_').replace('-','_')}:
            continue
        key = (number, *((x or '').casefold() for x in m.groups())) if m else (number,'','','')
        out.append({'evidence_id':row['evidence_id'],'source_document':rel.get('from_document'),
                    'target':key,'action':kind,'day':day_key(row.get('relation_effective_date') or rel.get('effective_date')),
                    'quote':str(row.get('text') or ''),'scope':rel.get('clauses'),'origin':'internal',
                    'transition':False})
    return out
