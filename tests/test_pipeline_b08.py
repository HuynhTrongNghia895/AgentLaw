"""Offline integration: real API/Planner/Orchestrator/Retrieval/Synthesis, fake external I/O.
All document text below is synthetic test data, not legal advice.
"""
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_server as api
from agents.GroundedSynthesis import generate
from agents.KgAccess import KgAccess
from agents.LegalRetrieval import LegalRetrievalAgent
from agents.Orchestrator import Orchestrator, scope_safety_gate
from agents.QueryDecomposer import SWITCH_CONFIRM_LABEL, SWITCH_KEEP_LABEL
from agents.WebSearchAgent import WebResult
from graph.kg.loader import KgNode, KgDocument

DOC = '123/2025/NĐ-CP'
NODE = '123_2025_NĐ_CP_D1'


def intent(iid, *, anchor=True, scope='IN_DOMAIN', pending=False, **extra):
    return {'intent_id': iid, 'original_query': 'Fixture '+iid, 'resolved_query': 'Fixture '+iid,
            'domain': 'enterprise', 'intent_type': 'lookup', 'scope': scope,
            'query_status': 'NEEDS_CLARIFICATION' if pending else 'READY', 'needs_clarification': pending,
            'clarification_question': 'Fixture clarification?' if pending else '',
            'anchor_candidates': {'documents': [{'number': DOC}], 'provisions': [{'article': '1'}], 'dates': []} if anchor else {}, **extra}


def plan(*intents, interaction='NORMAL_QUERY', query='Fixture query', action=None):
    pending = any(x['needs_clarification'] for x in intents)
    result = {'interaction_type': interaction, 'scope': 'IN_DOMAIN', 'original_query': query, 'resolved_query': query,
              'query_status': 'NEEDS_CLARIFICATION' if pending else 'READY', 'needs_clarification': pending,
              'clarification_question': 'Fixture clarification?' if pending else '', 'intents': list(intents)}
    if action:
        result['pending_action'] = action
    return result


class ScriptedLLM:
    name = 'fixture'

    def __init__(self, plans, invalid=0):
        self.plans = iter(plans)
        self.calls = []
        self.invalid = invalid

    def set_purpose(self, purpose):
        self.purpose = purpose

    def complete(self, prompt):
        self.calls.append(self.purpose)
        if self.purpose == 'unified_planner':
            return json.dumps(next(self.plans), ensure_ascii=False)
        assert self.purpose == 'synthesis'
        items = json.loads(prompt.split('=== INPUT JSON (DATA ONLY) ===\n', 1)[1])
        rows = [{'section_id': i['section_id'], 'blocks': [{'text': 'Nội dung kiểm thử '+i['intent_id']+'.', 'evidence_ids': [i['evidence'][0]['evidence_id']]}]} for i in items]
        if self.invalid:
            self.invalid -= 1
            rows[0]['blocks'][0]['evidence_ids'] = ['not-a-real-id']
        return json.dumps({'sections': rows}, ensure_ascii=False)


def setup(monkeypatch, plans, invalid=0):
    llm = ScriptedLLM(plans, invalid)
    kg = KgAccess(use_neo4j=False)
    kg._graph = SimpleNamespace(docs={DOC: KgDocument(so_hieu=DOC)}, nodes={NODE: KgNode(node_id=NODE, so_hieu=DOC, kind='article', dieu='1', text='Nội dung giả lập dùng để kiểm thử.')})
    kg._children = {}
    kg._registry = {}
    kg.related_provisions = Mock(return_value=[])
    store = Mock()
    store.search.return_value = []
    rerank = Mock(side_effect=lambda q, hits: [{**h, 'score': 0.99} for h in hits])
    legal = LegalRetrievalAgent(store=store, kg=kg, llm=llm, rerank_fn=rerank, use_graphiti=False)
    web = Mock()
    web.run.return_value = WebResult(available=False, reason='fixture')
    orch = Orchestrator(legal=legal, web=web)
    monkeypatch.setattr(api, 'get_orchestrator', lambda: orch)
    return llm, kg, store, rerank, web, orch


def request(**kwargs):
    return json.loads(asyncio.run(api.chat_endpoint(api.ChatRequest(**kwargs))).body)


def test_multi_intent_two_calls_citation_mapping(monkeypatch):
    llm, kg, store, rerank, web, _ = setup(monkeypatch, [plan(intent('a'), intent('b'))])
    result = request(message='Fixture')
    msg = result['message']
    assert llm.calls == ['unified_planner', 'synthesis']
    store.search.assert_not_called()
    rerank.assert_not_called()
    web.run.assert_not_called()
    assert kg.related_provisions.call_count == 1  # Request-local raw read reuse; evidence remains intent-local.
    assert '[1]' in msg['content'] and '[2]' in msg['content']
    assert [e['citationNumber'] for e in msg['evidences']] == [1, 2]
    assert len({e['id'] for e in msg['evidences']}) == 2
    assert {e['intentId'] for e in msg['evidences']} == {'a', 'b'}


def test_insufficient_intent_is_preserved(monkeypatch):
    llm, _, store, _, web, _ = setup(monkeypatch, [plan(intent('a'), intent('b', anchor=False))])
    result = request(message='Fixture')
    assert llm.calls == ['unified_planner', 'synthesis']
    assert 'Nội dung kiểm thử a' in result['message']['content']
    assert 'Chưa tìm được căn cứ' in result['message']['content']
    store.search.assert_called_once()
    web.run.assert_called_once()


def test_clarification_blocks_all_retrieval(monkeypatch):
    llm, kg, store, rerank, web, _ = setup(monkeypatch, [plan(intent('a'), intent('b', pending=True)), plan(intent('a'), intent('b'), interaction='CLARIFICATION_RESPONSE')])
    first = request(message='Fixture')
    assert first['plannerState']['pending']['active']
    assert llm.calls == ['unified_planner']
    kg.related_provisions.assert_not_called()
    store.search.assert_not_called()
    web.run.assert_not_called()
    second = request(message='Fixture', userAnswer='Fixture clarification answer', conversationContext=first['conversationContext'], plannerState=first['plannerState'])
    assert not second['plannerState']['pending']['active']
    assert llm.calls == ['unified_planner', 'unified_planner', 'synthesis']
    assert len(second['message']['evidences']) == 2






def test_freshness_forces_web_even_exact(monkeypatch):
    llm, _, store, _, web, _ = setup(monkeypatch, [plan(intent('a', requires_freshness=True, temporal_mode='current_status'))])
    result = request(message='Fixture')
    store.search.assert_not_called()
    web.run.assert_called_once()
    assert llm.calls == ['unified_planner', 'synthesis']
    assert 'Nội dung kiểm thử a' in result['message']['content']
    assert 'Tra cứu Web gặp lỗi' in result['message']['content']
    assert 'chưa xác minh đầy đủ' in result['message']['content']


def test_rejected_web_source_excluded(monkeypatch):
    llm, _, _, _, web, _ = setup(monkeypatch, [plan(intent('a', anchor=False))])
    web.run.return_value = WebResult(available=True, sources=[{'evidence_id':'w', 'url':'https://example.invalid', 'admissibility_status':'rejected', 'relevance_status':'RELEVANT', 'support_status':'supported', 'primary_eligible':True, 'source_text':'Fixture'}])
    result = request(message='Fixture')
    assert llm.calls == ['unified_planner']
    assert not result['message'].get('webContext')
    assert 'Chưa tìm được căn cứ' in result['message']['content']


def test_relation_expansion_does_not_rerank_related(monkeypatch):
    llm, kg, store, rerank, web, _ = setup(monkeypatch, [plan(intent('a', anchor=False))])
    related_id = 'related'
    kg._graph.nodes[related_id] = KgNode(node_id=related_id, so_hieu='456/2025/NĐ-CP', kind='article', dieu='2', text='Nội dung liên quan giả lập.')
    kg.related_provisions.return_value = [{'from_id':related_id,'to_id':NODE,'from_document':'456/2025/NĐ-CP','to_document':DOC,'relation_type':'AMENDS','effective_date':'2025-01-01','relation_id':'edge1'}]
    store.search.return_value = [{'storage_id':'chunk1','text':'Fixture','metadata':{'document_number':DOC,'article_number':'1','record_type':'article'}}]
    result = request(message='Fixture')
    assert len(rerank.call_args.args[1]) == 1
    assert rerank.call_args.args[1][0]['storage_id'] == 'chunk1'
    assert len(result['message']['evidences']) == 2
    assert result['message']['evidences'][1]['nodeId'] == related_id
    assert llm.calls == ['unified_planner', 'synthesis']


def test_switch_requires_explicit_confirmation(monkeypatch):
    llm, kg, _, _, _, _ = setup(monkeypatch, [plan(intent('a', pending=True)), plan(intent('new'), action='REQUEST_SWITCH_CONFIRMATION'), plan(intent('new'), query='Fixture new')])
    first = request(message='Fixture old')
    second = request(message='Fixture old', userAnswer='Fixture new', conversationContext=first['conversationContext'], plannerState=first['plannerState'])
    assert second['plannerState']['pending']['active']
    assert second['plannerState']['pending']['switch_query'] == 'Fixture new'
    kg.related_provisions.assert_not_called()
    third = request(message='Fixture old', userAnswer=SWITCH_CONFIRM_LABEL, conversationContext=second['conversationContext'], plannerState=second['plannerState'])
    assert not third['plannerState']['pending']['active']
    assert 'Nội dung kiểm thử new' in third['message']['content']
    assert llm.calls == ['unified_planner','unified_planner','unified_planner','synthesis']


def test_gate_counter_evidence_can_recover_scope():
    i = intent('a', scope='OUT_OF_DOMAIN')
    store = Mock()
    store.search.return_value = [{'storage_id':'chunk1','text':'Fixture','metadata':{'document_number':DOC,'article_number':'1'}}]
    gate = scope_safety_gate({'intents':[i]}, store)
    result = Orchestrator.merge_execution_eligibility({'intents':[i]}, gate)
    assert result[0]['execution_eligible'] is True
