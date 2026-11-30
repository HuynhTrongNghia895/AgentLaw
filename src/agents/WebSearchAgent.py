from __future__ import annotations

import hashlib
import json
import os
import re
import io
import gzip
import zlib
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from posixpath import normpath
from typing import Any
from urllib.parse import unquote, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV = PROJECT_ROOT / ".env"
if _ENV.exists():
    load_dotenv(_ENV)

# Domain-restriction bắt buộc (quyết định #9)
ALLOWED_DOMAINS: tuple[str, ...] = (
    "vbpl.vn",
    "chinhphu.vn",
    "thuvienphapluat.vn",
)

# The Government domain also hosts editorial and consultation sites. Search
# only its existing legal portals; document storage hosts are fetch-only.
SEARCH_HOSTS = {
    "vbpl.vn": ("vbpl.vn",),
    "chinhphu.vn": ("vanban.chinhphu.vn", "congbao.chinhphu.vn"),
    "thuvienphapluat.vn": ("thuvienphapluat.vn",),
}
OFFICIAL_DOMAINS = ALLOWED_DOMAINS[:2]
GOVERNMENT_FILE_HOSTS = {"datafiles.chinhphu.vn", "congbaocdn.chinhphu.vn"}


def legal_source_domain(url: str, *, allow_files: bool = False) -> str:
    """Resolve a legal document URL to one of the configured source domains."""
    try:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or parsed.username is not None:
            return ""
        if parsed.port not in {None, 80 if parsed.scheme == "http" else 443}:
            return ""
        host = (parsed.hostname or "").lower().rstrip(".").removeprefix("www.")
    except ValueError:
        return ""
    if allow_files and host in GOVERNMENT_FILE_HOSTS and parsed.path.lower().endswith(".pdf"):
        return "chinhphu.vn"
    for domain, hosts in SEARCH_HOSTS.items():
        if host in hosts:
            if domain == "thuvienphapluat.vn" and not normpath(unquote(parsed.path).replace("\\", "/")).lower().startswith("/van-ban/"):
                return ""
            return domain
    return ""


class _LegalRedirectHandler(HTTPRedirectHandler):
    def __init__(self, domains: set[str]) -> None:
        self.domains = domains

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if legal_source_domain(newurl, allow_files=True) not in self.domains:
            raise ValueError("source redirect outside allowed legal portals")
        return super().redirect_request(req, fp, code, msg, headers, newurl)

MAX_RESULTS = 3
# Search results must contain the query's explicit document anchor when one exists.
_DOC_RE = re.compile(r"\b\d{1,3}/\d{4}/(?:QH\d{1,2}|NĐ-?CP|TT-?BTC)\b", re.I)
_ARTICLE_RE = re.compile(r"\b(?:điều|article)\s+(\d+[A-Za-z]?)\b", re.I)
MAX_CONTENT_CHARS = 4000
MAX_SOURCE_BYTES = 12_000_000
MAX_SOURCE_TEXT_CHARS = 700_000


def document_url_key(url: str) -> tuple:
    """Known official document identifiers survive navigation parameters.

    Do not merge unrelated URLs based only on a guessed document number.
    """
    from urllib.parse import urlsplit,parse_qsl
    try: parts=urlsplit(url)
    except ValueError: return ('raw',url)
    host=(parts.hostname or '').casefold().rstrip('.')
    params=parse_qsl(parts.query,keep_blank_values=True)
    identifiers={k.casefold():v for k,v in params if v}
    if (host=='chinhphu.vn' or host.endswith('.chinhphu.vn')) and re.fullmatch(r'\d+',identifiers.get('docid','')):
        return ('chinhphu-document',identifiers['docid'])
    if (host=='vbpl.vn' or host.endswith('.vbpl.vn')) and re.fullmatch(r'\d+',identifiers.get('itemid','')):
        return ('vbpl-document',identifiers['itemid'])
    ignore={'anchor','utm_source','utm_medium','utm_campaign','utm_content','utm_term'}
    if not WebSearchAgent._official_domain(url): ignore.add('tab')
    return ('url',host,parts.path.rstrip('/'),tuple(sorted((k,v) for k,v in params if k.casefold() not in ignore)))


# Lexical signals are ranking features only, never proof of legal support.
_SEARCH_STOP = frozenset('những gì gồm các nào của về theo và hoặc cho với từ được không luật nghị định thông tư điều khoản văn bản pháp quy hiện hành tình trạng hiệu lực ngày năm mới nhất áp dụng sửa đổi bãi bỏ thay thế tra cứu việt nam đã ban hành'.split())


def _terms(value: str) -> set[str]:
    return {t for t in re.findall(r'[^\W\d_]+',str(value).casefold()) if len(t)>1 and t not in _SEARCH_STOP}


def _relevance(source, question: str) -> tuple[float,bool]:
    docs={x.casefold() for x in _DOC_RE.findall(question)}
    hay=(source.title+' '+source.content).casefold()
    anchored=bool(docs and any(d in hay for d in docs))
    terms=_terms(question)
    title_terms=_terms(source.title)
    content_terms=_terms(source.content)
    title_score=len(terms & title_terms)/max(len(terms),1)
    body_score=len(terms & content_terms)/max(len(terms),1)
    score=max(title_score,0.7*body_score)
    return score, anchored


def _legal_result_rank(source, question: str = "") -> tuple:
    score,anchor=_relevance(source,question)
    direct=bool(document_url_key(source.url)[0] in {'chinhphu-document','vbpl-document'} or _DOC_RE.search(source.title))
    status=bool(re.search(r'(?i)tình trạng hiệu lực|ngày hiệu lực',question))
    preferred_path=bool(re.search(r'(?i)thuoc.?tinh|hieu.?luc',source.url)) if status else bool(re.search(r'(?i)toan.?van|noi.?dung',source.url))
    # Rank candidates by relevance and prefer direct official documents.
    return (anchor, score>=0.25, source.authority_tier=='official' and direct, round(score,1), preferred_path, score, source.score)


def _stable_id(prefix: str, payload: Any) -> str:
    """Create a deterministic artifact identity; never use a UI/random id."""
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"{prefix}-{hashlib.sha256(encoded.encode('utf-8')).hexdigest()[:24]}"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class WebSource:
    """1 nguồn web đã lấy."""

    title: str = ""
    url: str = ""
    content: str = ""
    date: str = ""
    score: float = 0.0
    authority_tier: str = "unknown"
    source_text: str = field(default="", repr=False)
    source_excerpts: list[dict[str, Any]] = field(default_factory=list)
    source_sha256: str = ""
    full_text_fetched: bool = False
    fetch_status: str = "not_attempted"
    legal_extraction: dict[str, Any] = field(default_factory=dict)
    extraction_status: str = "EMPTY"
    primary_eligible: bool = False
    source_role: str = "UNVERIFIED"
    relevance_status: str = "UNCERTAIN"
    relevance_reason: str = ""
    support_status: str = "unassessed"
    temporal_status: str = "UNKNOWN"
    admissibility_status: str = "rejected"
    reject_reason: str = "unassessed"
    request_id: str = ""
    intent_id: str = ""
    result_id: str = ""
    source_id: str = ""
    evidence_id: str = ""
    fetched_at: str = ""
    source_version: str = ""
    query_time: str = ""

    def ensure_identity(self, *, request_id: str = "", intent_id: str = "", result_id: str = "") -> None:
        self.request_id = request_id or self.request_id
        self.intent_id = intent_id or self.intent_id
        self.result_id = result_id or self.result_id
        self.source_id = self.source_id or _stable_id("source", {"url": self.url, "title": self.title, "intent_id": self.intent_id})
        self.evidence_id = self.evidence_id or _stable_id("evidence", {"source_id": self.source_id, "content": self.source_text or self.content, "date": self.date})

    def to_dict(self) -> dict[str, Any]:

        return {
            "title": self.title,
            "url": self.url,
            "content": self.content,
            "source_text": "\n\n".join(e["text"] for e in self.source_excerpts),
            "source_excerpts": self.source_excerpts,
            "source_sha256": self.source_sha256,
            "date": self.date,
            "score": self.score,
            "authority_tier": self.authority_tier,
            "full_text_fetched": self.full_text_fetched,
            "fetch_status": self.fetch_status,
            "legal_extraction": self.legal_extraction,
            "extraction_status": self.extraction_status,
            "primary_eligible": self.primary_eligible,
            "source_role": self.source_role,
            "relevance_status": self.relevance_status,
            "relevance_reason": self.relevance_reason,
            "support_status": self.support_status,
            "temporal_status": self.temporal_status,
            "admissibility_status": self.admissibility_status,
            "reject_reason": self.reject_reason,
            "request_id": self.request_id,
            "intent_id": self.intent_id,
            "result_id": self.result_id,
            "source_id": self.source_id,
            "evidence_id": self.evidence_id,
            "fetched_at": self.fetched_at,
            "source_version": self.source_version,
            "query_time": self.query_time,
        }

    def is_admissible(self) -> bool:
        return (
            self.admissibility_status == "admissible"
            and self.relevance_status == "RELEVANT"
            and self.support_status == "supported"
            and self.temporal_status in {"APPLICABLE", "UNKNOWN"}
        )

    def reject(self, reason: str, *, relevance: str = "IRRELEVANT") -> None:
        self.relevance_status = relevance
        self.relevance_reason = reason
        self.admissibility_status = "rejected"
        self.reject_reason = reason

    def assess(self, *, supported: bool, temporal_status: str = "UNKNOWN") -> None:
        self.temporal_status = temporal_status
        self.support_status = "supported" if supported else "unsupported"
        self.relevance_status = "RELEVANT" if supported else "IRRELEVANT"
        self.relevance_reason = "claim_supported" if supported else "no_claim_support"
        qualified = bool(self.primary_eligible and self.full_text_fetched and self.source_id and self.evidence_id and self.url)
        self.source_role = (
            "LEGAL_CONFIRMATION" if qualified and self.authority_tier == "official" else
            "LEGAL_TEXT_COPY" if qualified else "UNVERIFIED"
        )
        temporal_ok = self.temporal_status in {"APPLICABLE", "UNKNOWN"}
        self.admissibility_status = "admissible" if supported and qualified and temporal_ok else "rejected"
        self.reject_reason = "" if self.admissibility_status == "admissible" else "source_qualification_failed"

    def to_prompt_block(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "url": self.url,
            "date": self.date,
            "authority_tier": self.authority_tier,
            "content": self.content,
        }


@dataclass
class WebResult:
    """Kết quả Web Agent."""

    sources: list[WebSource] = field(default_factory=list)
    summary: str = ""
    available: bool = True
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sources": [s.to_dict() for s in self.sources],
            "summary": self.summary,
            "available": self.available,
            "reason": self.reason,
        }


class WebSearchAgent:
    """Agent tra cứu web có giới hạn domain."""

    def __init__(
        self,
        api_key: str | None = None,
        domains: tuple[str, ...] = ALLOWED_DOMAINS,
        max_results: int = MAX_RESULTS,
        source_fetcher: Any = None,
    ) -> None:
        self.api_key = (
            api_key
            or os.getenv("TAVILY_API_KEY", "")
            or ""
        ).strip()
        self.domains = tuple(d for d in ALLOWED_DOMAINS if d in domains)
        self.max_results = max_results
        self.source_fetcher = source_fetcher
        self._client: Any = None
        self._client_failed = False

    # -- Hạ tầng -----------------------------------------------------------

    def available(self) -> bool:
        """Có dùng được Tavily không?"""
        if not self.api_key:
            return False
        if self._client_failed:
            return False
        if self._client is None:
            try:
                from tavily import TavilyClient

                self._client = TavilyClient(api_key=self.api_key)
            except Exception:
                # tavily chưa cài -> degrade, không lỗi
                self._client_failed = True
                return False
        return True

    # -- Tìm kiếm ----------------------------------------------------------

    def search(self, question: str, *, official_only: bool = False) -> WebResult:
        """Tìm nguồn web cho câu hỏi (chỉ trong domain cho phép)."""
        domains = OFFICIAL_DOMAINS if official_only else self.domains
        return self._search(question, domains)

    def _search(self, question: str, domains: tuple[str, ...]) -> WebResult:
        question = (question or "").strip()
        if not question:
            return WebResult(
                available=False, reason="Câu hỏi rỗng"
            )
        if not self.available():
            return WebResult(
                available=False,
                reason=(
                    "Chưa cấu hình TAVILY_API_KEY / tavily chưa cài -> "
                    "bỏ qua nhánh web (không ảnh hưởng nhánh nội bộ)"
                ),
            )

        domains = tuple(d for d in domains if d in self.domains)
        search_hosts = [host for domain in domains for host in SEARCH_HOSTS[domain]]
        if not search_hosts:
            return WebResult(available=False, reason="Không có nguồn được cấu hình cho truy vấn")
        try:
            raw = self._client.search(
                query=question,
                include_domains=search_hosts,
                include_domains_mode="restrict",
                max_results=max(self.max_results, min(10, self.max_results * 3)),
                search_depth="advanced",
            )
        except Exception as exc:
            return WebResult(
                available=False,
                reason=f"Tavily lỗi: {exc}",
            )

        sources: list[WebSource] = []
        for item in (raw or {}).get("results", []):
            url = str(item.get("url") or "")
            domain = legal_source_domain(url)
            if domain not in domains:
                continue
            content = str(item.get("content") or "")
            title = str(item.get("title") or "")
            source = WebSource(
                title=title,
                url=url,
                content=content[:MAX_CONTENT_CHARS],
                date=str(
                    item.get("published_date")
                    or item.get("date")
                    or ""
                ),
                score=float(item.get("score") or 0.0),
                authority_tier=(
                    "official" if self._official_domain(url) else "secondary"
                ),
            )
            source.ensure_identity(result_id=_stable_id("result", {"query": question, "url": url}))
            rel, anchor = _relevance(source,question)
            if not anchor and rel < 0.20:
                continue
            sources.append(source)

        if not sources:
            return WebResult(
                available=False,
                reason="Không có nguồn nào trong domain được phép",
            )

        # Prefer official candidates, then search score. Deduplicate URLs before
        # spending the fetch budget; ranking does not establish legal validity.
        ranked = sorted(sources, key=lambda s: _legal_result_rank(s, question), reverse=True)
        unique, seen = [], set()
        for source in ranked:
            key=document_url_key(source.url)
            if key not in seen:
                seen.add(key)
                unique.append(source)
        return WebResult(sources=unique[:self.max_results], available=True)

    @staticmethod
    def _domain_allowed(url: str) -> bool:
        return bool(legal_source_domain(url))

    @staticmethod
    def _official_domain(url: str) -> bool:
        return legal_source_domain(url, allow_files=True) in OFFICIAL_DOMAINS

    def run(self, question: str, *, official_only: bool = False) -> WebResult:
        """Search official portals first, then qualify legal text from the fallback source."""
        runtime = None
        started = time.perf_counter()
        try:
            from .tracing import current_runtime_trace
            runtime = current_runtime_trace()
        except Exception:
            pass
        question = (question or "").strip()
        result = self.search(question, official_only=True)
        self._qualify_sources(question, result)
        if (not official_only and ALLOWED_DOMAINS[2] in self.domains
                and (result.available or result.reason.startswith("Không có nguồn"))
                and not any(s.is_admissible() for s in result.sources)):
            secondary = self._search(question, (ALLOWED_DOMAINS[2],))
            self._qualify_sources(question, secondary)
            result.sources.extend(secondary.sources)
            if secondary.available:
                result.available, result.reason = True, ""
            elif not result.available or not secondary.reason.startswith("Không có nguồn"):
                result.reason = secondary.reason
        if runtime is not None:
            runtime.event("web_run", status="ok" if result.available else "empty",
                          source_count=len(result.sources),
                          duration_ms=int((time.perf_counter() - started) * 1000))
        return result

    def _qualify_sources(self, question: str, result: WebResult) -> None:
        from .LegalSourceExtractor import extract_legal_evidence, html_to_text

        requested_docs = {number.casefold() for number in _DOC_RE.findall(question)}
        requested_articles = {article.casefold() for article in _ARTICLE_RE.findall(question)}
        for source in result.sources:
            try:
                domain = legal_source_domain(source.url)
                if domain not in self.domains:
                    raise ValueError("source domain is not allowed")
                if self.source_fetcher:
                    raw = self.source_fetcher(source.url)
                else:
                    source.url, raw = self._fetch_source_text(source.url)
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                raw = str(raw or "")
                source_text = html_to_text(raw) if "<" in raw and ">" in raw else raw
                source_text = re.sub(r"\r\n?", "\n", source_text).strip()
            except Exception as exc:
                source.fetch_status = f"unavailable: {type(exc).__name__}"
                source.reject("fetch_failed", relevance="UNCERTAIN")
                continue

            source.full_text_fetched = bool(source_text) and len(source_text) <= MAX_SOURCE_TEXT_CHARS
            if not source.full_text_fetched:
                source.fetch_status = "truncated" if source_text else "empty"
                source.reject("fetch_incomplete", relevance="UNCERTAIN")
                continue

            source.fetch_status = "fetched"
            source.source_text = source_text
            source.source_sha256 = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
            source.fetched_at = _now_iso()
            source.source_version = _stable_id("version", source_text)
            source.source_id = source.evidence_id = ""
            source.ensure_identity()
            extraction = extract_legal_evidence(
                source_text, title=source.title, url=source.url,
                official=domain in OFFICIAL_DOMAINS, full_text=True,
            )
            source.legal_extraction = extraction
            source.extraction_status = str(extraction.get("extraction_status") or "EMPTY")
            if not extraction.get("source_document_identity_verified"):
                source.reject("document_identity_unverified", relevance="UNCERTAIN")
                continue

            source.source_excerpts = self._select_excerpts(question, source)
            number = str(extraction.get("source_document") or "").casefold()
            matching_relations = [
                relation["verified_relationship"] for relation in extraction.get("relations") or []
                if str((relation.get("verified_relationship") or {}).get("to_document") or "").casefold() in requested_docs
            ]
            target_articles = {
                str(provision.get("article") or "").casefold()
                for proof in matching_relations for provision in proof.get("affected_provisions") or []
            }
            own_document = not requested_docs or number in requested_docs
            matched_articles = {e["article"].casefold() for e in source.source_excerpts if e["article"]}
            if not own_document and not matching_relations:
                source.reject("document_mismatch")
                continue
            if requested_articles and not (
                requested_articles.intersection(matched_articles if own_document else target_articles)
                or (not own_document and "" in target_articles)
            ):
                source.reject("anchor_or_provision_mismatch")
                continue
            proof_text = "\n".join(e["text"] for e in source.source_excerpts)
            relevance, _ = _relevance(WebSource(title=source.title, content=proof_text), question)
            if not requested_docs and relevance < 0.20:
                source.reject("topic_mismatch")
                continue
            source.primary_eligible = bool(source.source_excerpts)
            source.assess(supported=source.primary_eligible)

    @staticmethod
    def _select_excerpts(question: str, source: WebSource) -> list[dict[str, Any]]:
        """Select intact, quote-backed sections. Preserve legal relationship quotes.

        A selected excerpt is candidate evidence, not proof of complete relevance.
        Do not truncate a provision and pretend it is the whole provision.
        """
        from .LegalSourceExtractor import _article_sections
        text = source.source_text
        if not text.strip():
            return []
        requested = {article.casefold() for article in _ARTICLE_RE.findall(question)}
        sections = [(str(article), section.strip()) for article, section in _article_sections(text) if section.strip()]
        candidates = []
        identity_quote = (source.legal_extraction or {}).get("source_document_identity_excerpt")
        if identity_quote and identity_quote in text:
            candidates.append(("", identity_quote))
        for exception in ((source.legal_extraction or {}).get("entry_date_evidence") or {}).get("exceptions") or []:
            quote=exception.get("quote")
            if quote and quote in text:
                candidates.append(("",quote))
        status_quote = (source.legal_extraction or {}).get("document_status_excerpt")
        if status_quote and status_quote in text:
            candidates.append(("", status_quote))
        for rel in (source.legal_extraction or {}).get("relations") or []:
            proof = rel.get("verified_relationship") or {}
            if requested and not any((not p.get("article") or str(p.get("article")).casefold() in requested) for p in proof.get("affected_provisions", [])):
                continue
            if rel.get("status") == "verified":
                for quote in (proof.get("source", {}).get("excerpt"), proof.get("source", {}).get("effective_date_excerpt")):
                    if quote and quote in text:
                        candidates.append(("", quote))
        if requested:
            candidates.extend((article, section) for article, section in sections if article.casefold() in requested)
        elif not sections and len(text) <= 16000:
            candidates.append(("",text))
        else:
            # Lexical candidate selection only; no legal relevance claim.
            terms = _terms(question)
            ranked = sorted(sections, key=lambda s: (len(terms & _terms(s[1].splitlines()[0]))*2 + len(terms & _terms(s[1]))), reverse=True)
            candidates.extend((a,t) for a,t in ranked[:4] if a and terms & _terms(t))
        pub_quote = (source.legal_extraction or {}).get("publication_date_excerpt")
        if pub_quote and pub_quote in text:
            candidates.insert(0, ("", pub_quote))
        effective_quote = (source.legal_extraction or {}).get("effective_date_excerpt")
        if effective_quote and effective_quote in text:
            # Date/status proofs are not dependent on the lexical section rank.
            candidates.insert(0, ("", effective_quote))
        selected, seen, total = [], set(), 0
        for article, quote in candidates:
            if not quote or quote in seen or quote not in text or len(quote) > 20000 or total + len(quote) > 36000:
                continue
            seen.add(quote)
            total += len(quote)
            selected.append({"article": article, "text": quote, "start": text.index(quote), "length": len(quote)})
        return selected

    def _fetch_source_text(self, url: str) -> tuple[str, str]:
        """Read a legal document and return its validated final URL and text."""
        domain = legal_source_domain(url)
        if domain not in self.domains:
            raise ValueError("source domain is not allowed")
        request = Request(url, headers={"User-Agent": "LexAsk/1.0 legal-source-reader", "Accept-Encoding":"identity"})
        domains = set(self.domains).intersection(OFFICIAL_DOMAINS) if domain in OFFICIAL_DOMAINS else {domain}
        opener = build_opener(_LegalRedirectHandler(domains))
        with opener.open(request, timeout=12) as response:
            final_url = response.geturl()
            if legal_source_domain(final_url, allow_files=True) not in domains:
                raise ValueError("source redirected outside allowed legal portals")
            content_type = response.headers.get("Content-Type", "").lower()
            data = response.read(MAX_SOURCE_BYTES + 1)
            if len(data) > MAX_SOURCE_BYTES:
                raise ValueError("source exceeds size limit")
            encoding = response.headers.get("Content-Encoding", "").lower()
            if encoding == 'gzip' or data.startswith(b'\x1f\x8b'):
                with gzip.GzipFile(fileobj=io.BytesIO(data)) as compressed:
                    data = compressed.read(MAX_SOURCE_BYTES+1)
            elif encoding == 'deflate':
                data = zlib.decompressobj().decompress(data, MAX_SOURCE_BYTES+1)
            elif encoding not in ('','identity'):
                raise ValueError('unsupported content encoding')
            if len(data)>MAX_SOURCE_BYTES:
                raise ValueError('decoded source exceeds size limit')
            if 'application/pdf' in content_type or data.startswith(b'%PDF-'):
                from pypdf import PdfReader
                pdf=PdfReader(io.BytesIO(data))
                if len(pdf.pages)>300:
                    raise ValueError('PDF exceeds page limit')
                text='\n'.join(page.extract_text() or '' for page in pdf.pages)
                if not text.strip():
                    raise ValueError('PDF has no extractable text layer')
                return final_url, text
            if not any(kind in content_type for kind in ('text/html','text/plain','application/xhtml')):
                raise ValueError('unsupported source format')
            charset_match=re.search(r'charset=([\w-]+)',content_type)
            return final_url, data.decode(charset_match.group(1) if charset_match else 'utf-8',errors='replace')



__all__ = [
    "ALLOWED_DOMAINS",
    "MAX_CONTENT_CHARS",
    "MAX_RESULTS",
    "WebResult",
    "WebSearchAgent",
    "WebSource",
]
