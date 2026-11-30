"""Request-local comparison of internal and external legal evidence.

No version store, no synthesis, no search and no execution decisions. An entry
into force date establishes an entry event, not proof of continuing validity.
Only authenticated, scope-matched statements establish status or change facts.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re
from .WebQueryBuilder import day_key, requested_days
from .LegalIdentity import scope_key, scopes_overlap, row_value, official_text
from .LegalSourceExtractor import web_events, internal_events


TEMPORAL_MODES = frozenset({'effective_date', 'current_status', 'as_of_status',
                            'compare_versions', 'latest_publication'})


def temporal_requested(record: dict) -> bool:
    return record.get('temporal_mode') in TEMPORAL_MODES


def entry_day(row: dict) -> str:
    return day_key(row_value(row, 'effective_date'))


def _current_observation(row: dict, day: str) -> bool:
    try:
        tz = timezone(timedelta(hours=7))
        observed = datetime.fromisoformat(str(row.get('fetched_at') or ''))
        return bool(observed.tzinfo and observed.astimezone(tz).date().isoformat() == day)
    except (ValueError, TypeError):
        return False


def _normal_text(text: str) -> str:
    # Ignore only representation artifacts, not substantive wording.
    text = re.sub(r'(?im)^\s*\(Hiệu lực văn bản từ [^\n]+\)\s*$', '', text)
    text = re.sub(r'(?im)^\s*(?:Khoản\s+)?(\d+[a-z]?)\.\s*', r'\1. ', text)
    return ' '.join(text.casefold().split())


def provision_text(text: str, key: tuple) -> str:
    """Exact hierarchy lookup; an ambiguous coordinate never matches a sibling."""
    from .LegalSourceExtractor import _article_sections
    _, article, clause, point = key
    if not article or (point and not clause):
        return ''
    matches = [s for a, s in _article_sections(text) if a.casefold() == article]
    if len(matches) != 1:
        return ''
    body = matches[0]
    for value, pattern in ((clause, r'(?im)^\s*(?:Khoản\s+)?(\d+[a-z]?)\.[ \t]*'),
                           (point, r'(?im)^\s*(?:Điểm\s+)?([a-zđ])\)[ \t]*')):
        if not value:
            continue
        marks = list(re.finditer(pattern, body))
        found = [(i,m) for i,m in enumerate(marks) if m[1].casefold() == value]
        if len(found) != 1:
            return ''
        i, m = found[0]
        body = body[m.start():marks[i+1].start() if i+1 < len(marks) else len(body)].strip()
    return body


def compare_sources(record: dict, primary: list[dict], related: list[dict], web: list[dict]) -> dict:
    """Compare one intent once. Return facts and scope-specific observations.

    Comparisons never infer legal conflict from different provisions or assume
    that absence of an amendment proves applicability. A more recent act only
    supplies an operative change if a dated relationship proves that scope.
    """
    mode = record.get('temporal_mode')
    days = requested_days(record)
    anchors = record.get('anchor_candidates') or {}
    direct_doc = bool(anchors.get('documents') and not anchors.get('provisions') and record.get('anchor_scope') != 'context' and mode in {'effective_date','current_status','as_of_status'})
    official = [w for w in web if official_text(w)]
    ie = internal_events(related)
    we = [event for w in official for event in web_events(w)]
    events = ie + we
    facts = []
    comparisons = []
    observations = []
    groups = []
    internal_numbers = {scope_key(r)[0] for r in primary if scope_key(r)[0]}
    for row in primary:
        key = scope_key(row)
        start = entry_day(row)
        if start:
            facts.append({'kind':'entry_date','document':key[0],'date':start,'evidence_ids':[row['evidence_id']], 'origin':'internal'})
        observations.append({'evidence_id':row['evidence_id'],'origin':'internal','target':key,'entry_date':start})
        for w in official:
            ext = w['legal_extraction']
            if key[0] != str(ext.get('source_document') or '').casefold():
                continue
            start_web = day_key(ext.get('effective_date')) if ext.get('document_entry_date_verified') else ''
            body = provision_text(w.get('source_text',''),key) if key[1] else ''
            a,b = _normal_text(str(row.get('text') or '')), _normal_text(body)
            comparison = {'internal_id':row['evidence_id'],'web_id':w['evidence_id'],'target':key,
                          'entry_date_agrees':bool(start and start_web and start == start_web),
                          'entry_date_differs':bool(start and start_web and start != start_web),
                          'content_agrees':bool(a and b and a == b), 'content_differs':bool(a and b and a != b)}
            comparisons.append(comparison)
    for w in official:
        ext = w['legal_extraction']; number = str(ext.get('source_document') or '').casefold()
        eid = w['evidence_id']; start = day_key(ext.get('effective_date')) if ext.get('document_entry_date_verified') else ''
        pub = day_key(ext.get('publication_date'))
        observed = {'evidence_id':eid,'origin':'web','target':(number,'','',''),'entry_date':start,'publication_date':pub}
        observations.append(observed)
        if start and ext.get('effective_date_excerpt') and ext['effective_date_excerpt'] in w.get('source_text',''):
            facts.append({'kind':'entry_date','document':number,'date':start,'evidence_ids':[eid], 'origin':'web','quote':ext.get('effective_date_excerpt')})
        if pub and ext.get('publication_date_excerpt') and ext['publication_date_excerpt'] in w.get('source_text',''):
            facts.append({'kind':'publication','document':number,'date':pub,'evidence_ids':[eid],'origin':'web','quote':ext['publication_date_excerpt']})
        if ext.get('document_status_identity_verified') and ext.get('document_effective_status') and ext.get('document_status_excerpt') in w.get('source_text',''):
            for day in days:
                if _current_observation(w,day):
                    facts.append({'kind':'document_status','document':number,'date':day,'status':ext['document_effective_status'],'evidence_ids':[eid],'origin':'web','quote':ext['document_status_excerpt']})
    for ev in events:
        # Compare matching operation, not every newer publication.
        if not ev['day']:
            continue
        facts.append({'kind':'change','document':ev['source_document'],'target':ev['target'],'date':ev['day'],
                      'action':ev['action'],'quote':ev['quote'],'origin':ev['origin'],'evidence_ids':[ev['evidence_id']]})
    for day in days:
        eligible_internal = [r['evidence_id'] for r in primary if entry_day(r) and entry_day(r) <= day]
        eligible_web = [w['evidence_id'] for w in official if w['legal_extraction'].get('document_entry_date_verified') and (d:=day_key(w['legal_extraction'].get('effective_date'))) and d <= day]
        # Unknown entry dates can support a reference today, not an assertion
        # of historical applicability. Future texts are never operative early.
        today = day_key(record.get('query_time')) or datetime.now(timezone(timedelta(hours=7))).date().isoformat()
        if day == today:
            eligible_internal += [r['evidence_id'] for r in primary if not entry_day(r)]
            eligible_web += [w['evidence_id'] for w in official if not day_key(w['legal_extraction'].get('effective_date'))]
        changes = [e for e in events if e['day'] and e['day'] <= day]
        affected = [r['evidence_id'] for r in primary if any(scopes_overlap(scope_key(r),e['target']) for e in changes)]
        excluded = [r['evidence_id'] for r in primary if r['evidence_id'] not in eligible_internal]
        # Old Web copies cannot be used as the operative rule if a later
        # authenticated event targets their document. Keep source in trace.
        affected_web = [w['evidence_id'] for w in official if any(e['target'][0] == str(w['legal_extraction'].get('source_document') or '').casefold() for e in changes)]
        requested = {str(d.get('number') or '').casefold() for d in anchors.get('documents') or [] if d.get('number')}
        scoped_statuses = {n:{f['status'] for f in facts if f['kind']=='document_status' and f['date']==day and f['document']==n} for n in requested}
        for n in requested:
            ended=[e for e in changes if e['origin']=='web' and e['target']==(n,'','','') and e['action'] in {'REPEALS','REPLACES'} and not e['transition']]
            if ended:
                scoped_statuses[n].add('not_in_force')
                for e in ended:
                    facts.append({'kind':'document_status','document':n,'date':day,'status':'not_in_force','origin':'web','quote':e['quote'],'evidence_ids':[e['evidence_id']]})
        date_verified = bool(requested and all(any(f['kind']=='entry_date' and f['document']==n and f['origin']=='web' for f in facts) and len({f['date'] for f in facts if f['kind']=='entry_date' and f['document']==n})==1 for n in requested))
        status_verified = bool(direct_doc and requested and all(len(v)==1 for v in scoped_statuses.values()) and not any(c['entry_date_differs'] for c in comparisons))
        status_conflict=any(len(v)>1 for v in scoped_statuses.values())
        # Content corroboration is reported separately from legal applicability.
        # Never fabricate a validity interval or certify a provision just because
        # its parent act is in force. A matched scope is still useful evidence.
        corroborated = [c for c in comparisons if c['content_agrees'] and c['internal_id'] in eligible_internal and c['internal_id'] not in affected and c['web_id'] in eligible_web and c['web_id'] not in affected_web and not c['entry_date_differs']]
        # A positive current official status and matching scoped text can
        # establish the result of this comparison, not a global guarantee
        # about every provision or every subsequent legal instrument.
        positive_status_docs={f['document'] for f in facts if f['kind']=='document_status' and f['date']==day and f['status']=='in_force'}
        negative_status_docs={f['document'] for f in facts if f['kind']=='document_status' and f['date']==day and f['status']!='in_force'}
        confirmed_scopes=[c for c in corroborated if c['target'][0] in positive_status_docs-negative_status_docs and c['entry_date_agrees']]
        required_ids={r['evidence_id'] for r in primary if scope_key(r)[1] and r['evidence_id'] in eligible_internal}
        matched_ids={c['internal_id'] for c in confirmed_scopes}
        content_verified=bool(mode=='current_status' and not direct_doc and required_ids and required_ids<=matched_ids and not affected and not status_conflict and not any(c['entry_date_differs'] for c in comparisons))
        groups.append({'date':day,'internal_ids':eligible_internal,'web_ids':[i for i in eligible_web if i not in affected_web], 'excluded_future_ids':excluded,
                       'affected_internal_ids':affected,'change_ids':list(dict.fromkeys(e['evidence_id'] for e in changes)),
                       'corroborated_scopes':[c['target'] for c in corroborated], 'status_conflict':status_conflict,
                       'verified':date_verified if mode=='effective_date' and direct_doc else (status_verified or content_verified) if mode in {'current_status','as_of_status'} else False})
    return {'mode':mode,'dates':days,'groups':groups,'observations':observations,'comparisons':comparisons,
            'facts':facts,'verified':bool(groups and all(g['verified'] for g in groups)),
            'has_internal':bool(primary),'has_official_web':bool(official),
            'unresolved_difference':any(c['entry_date_differs'] for c in comparisons) or any(g['status_conflict'] for g in groups)}
