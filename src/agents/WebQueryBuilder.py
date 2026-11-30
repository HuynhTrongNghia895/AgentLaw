"""Build concise search objectives from the Planner's intent and verified hints.

No semantic classification here. Date parsing is structural; search hints do
not establish legal identity or applicability. Dates remain independent.
"""
from __future__ import annotations
from datetime import datetime, timedelta, timezone
from typing import Any
import re


def day_key(value: Any) -> str:
    for fmt in ('%Y-%m-%d','%d/%m/%Y'):
        try:
            return datetime.strptime(str(value)[:10],fmt).date().isoformat()
        except (ValueError,TypeError):
            pass
    return ''


def requested_days(record: dict) -> list[str]:
    values = record.get('temporal_targets') or (record.get('anchor_candidates') or {}).get('dates')
    if not values:
        if record.get('temporal_mode') in {'compare_versions','as_of_status'}:
            return []  # Never invent a point within a year or a period.
        values = [record.get('query_time') or datetime.now(timezone(timedelta(hours=7))).date().isoformat()]
    values = values if isinstance(values,list) else [values]
    days = [day_key(v) for v in values]
    return list(dict.fromkeys(days)) if all(days) else []


def _query(*parts: str) -> str:
    out=[]
    for part in parts:
        text=' '.join(str(part or '').split()).strip(' ?')
        if text and text.casefold() not in ' '.join(out).casefold():
            out.append(text)
    return ' '.join(out)


def _identity(record: dict) -> tuple[str,str]:
    anchors=record.get('anchor_candidates') or {}
    invalid=(record.get('anchor_verification') or {}).get('reason') in {'document_name_mismatch','document_name_unverified'}
    docs=[];refs=[]
    for d in anchors.get('documents') or []:
        name=str(d.get('name') or '')
        number=str(d.get('number') or '')
        if invalid and name:
            docs.append(name)
        elif number or name:
            docs.append(number or name)
    for p in anchors.get('provisions') or []:
        if not p.get('article'):continue
        refs.append(_query(f"điểm {p['point']}" if p.get('point') else '',f"khoản {p['clause']}" if p.get('clause') else '',f"Điều {p['article']}",str(p.get('document_number') or '') if len(docs)>1 and not invalid else ''))
    return _query(*docs),_query(*refs)


def _topic(record: dict) -> str:
    # The Planner already rewrites the legal subject, excluding comparison
    # instructions and exact time targets. Do not paraphrase it with heuristics.
    return _query(record.get('retrieval_query') or record.get('resolved_query') or record.get('original_query') or '')


def build_web_queries(record: dict) -> list[str]:
    identity,refs=_identity(record);topic=_topic(record);mode=record.get('temporal_mode')
    if not (topic or identity):return []
    direct=bool(identity and record.get('anchor_scope')!='context' and not refs and mode in {'effective_date','current_status','as_of_status'})
    if direct and mode=='effective_date':return [_query(identity,'điều khoản thi hành ngày hiệu lực')]
    if direct and mode=='current_status':return [_query(identity,'tình trạng hiệu lực')]
    days=requested_days(record)
    subject=identity if direct else _query(identity,refs,topic)
    if mode in {'as_of_status','compare_versions'} and days:
        # Each search has exactly one requested date; no rival dates or the
        # entire multi-date question concatenated into every search.
        for d in days:
            dt=datetime.strptime(d,'%Y-%m-%d')
            for literal in (d,dt.strftime('%d/%m/%Y'),f'{dt.day}/{dt.month}/{dt.year}'):
                subject=subject.replace(literal,' ')
        today=day_key(record.get('query_time')) or datetime.now(timezone(timedelta(hours=7))).date().isoformat()
        return list(dict.fromkeys(_query(subject,datetime.strptime(d,'%Y-%m-%d').strftime('%d/%m/%Y'), 'đã ban hành dự thảo' if d>today else 'quy định áp dụng') for d in days))
    if mode=='current_status':return [_query(subject,'quy định hiện hành')]
    if mode=='latest_publication':return [_query(subject,'văn bản mới sửa đổi')]
    if mode=='effective_date':return [_query(subject,'ngày hiệu lực')]
    if record.get('requires_relationship_verification') or record.get('intent_type')=='legal_relationship':return [_query(subject,'sửa đổi bãi bỏ thay thế')]
    return [_query(subject)]


def build_web_query(record: dict) -> str:
    queries=build_web_queries(record)
    return queries[0] if queries else ''


def followup_queries(record: dict, initial: list[str]) -> list[str]:
    """Choose specific missing source objectives after the first search.

    Only explicit dates, authenticated replacement references, and canonical
    retrieval identities inform the follow-up. No arbitrary top-hit narrowing.
    """
    from .LegalIdentity import official_text, scope_key
    from .LegalSourceExtractor import web_events
    identity,refs=_identity(record);topic=_topic(record);mode=record.get('temporal_mode')
    if not (identity or topic):
        return []
    sources=record.get('web_sources') or []
    official=[w for w in sources if official_text(w)]
    days=requested_days(record)
    results=[]
    direct=bool(identity and not refs and record.get('anchor_scope')!='context' and mode in {'effective_date','current_status','as_of_status'})
    if direct and mode in {'effective_date','current_status'}:
        field='document_entry_date_verified' if mode=='effective_date' else 'document_status_identity_verified'
        if not any(w['legal_extraction'].get(field) for w in official):
            results.append(_query(identity,'Cơ sở dữ liệu quốc gia văn bản pháp luật','ngày hiệu lực' if mode=='effective_date' else 'tình trạng hiệu lực'))
    elif mode in {'compare_versions','as_of_status'} and days:
        events=[ev for w in official for ev in web_events(w)]
        for day in days:
            # Follow an explicit predecessor reference when a successor starts
            # after the requested date. This is a search objective, not a
            # finding that the predecessor applied at that time.
            predecessor=[e['target'][0] for e in events if e['action']=='REPLACES' and not e['target'][1] and e['day']>day]
            if predecessor:
                results.extend(_query(n,topic,day) for n in dict.fromkeys(predecessor))
            elif not any(day_key(w['legal_extraction'].get('effective_date')) and day_key(w['legal_extraction']['effective_date'])<=day and any(x.get('article') for x in w.get('source_excerpts') or []) for w in official):
                results.append(_query(identity,refs,topic,day,'văn bản có hiệu lực trước thời điểm này'))
    elif mode in {'current_status','latest_publication','effective_date'} or record.get('requires_relationship_verification'):
        # Follow exact amendment sources identified by the KG, not the first
        # primary semantic candidate. Limit I/O by distinct source objective.
        changes=[]
        for r in record.get('legal_context') or []:
            rel=r.get('relation') or {}
            if rel.get('canonical_status')=='unverified' or rel.get('direction')!='incoming' or r.get('relation_type') not in {'AMENDS','REPEALS','REPLACES'}:continue
            number=str(rel.get('from_document') or '')
            if number and not any(str(w['legal_extraction'].get('source_document') or '').casefold()==number.casefold() for w in official):
                changes.append(_query(number,str(rel.get('to_document') or ''),'sửa đổi hiệu lực'))
        results.extend(list(dict.fromkeys(changes))[:3])
        if not official or not any(w['legal_extraction'].get('document_entry_date_verified') for w in official):
            results.append(_query(identity,refs,topic,'văn bản pháp luật'))
    elif not official:
        results.append(_query(identity,refs,topic,'văn bản pháp luật'))
    seen={q.casefold() for q in initial}
    return [q for q in dict.fromkeys(results) if q and q.casefold() not in seen]
