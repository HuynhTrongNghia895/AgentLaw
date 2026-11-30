"""B01 API transport and dependency regression tests (no external services)."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import sys

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_server as api


def plan(pending=False, followup=False):
    status = 'NEEDS_CLARIFICATION' if pending else 'READY'
    question = 'Bạn muốn hỏi văn bản nào?' if pending else ''
    return dict(planner_contract='unified_v1', interaction_type='CLARIFICATION_RESPONSE' if followup else 'NORMAL_QUERY', scope='IN_DOMAIN', query_status=status, needs_clarification=pending, original_query='Điều 33 Nghị định 168', resolved_query='Điều 33 Nghị định 168', clarification_question=question, intents=[dict(intent_id='i1', scope='IN_DOMAIN', query_status=status, needs_clarification=pending, clarification_question=question, original_query='Điều 33 Nghị định 168', resolved_query='Điều 33 Nghị định 168', anchor_candidates={})])


def setup(monkeypatch, plans, results):
    planner = Mock()
    planner.plan.side_effect = plans
    factory = Mock(return_value=planner)
    orch = SimpleNamespace(legal=SimpleNamespace(llm=object(), store=object()), run=Mock(side_effect=results))
    gate = Mock(return_value={'intents': []})
    monkeypatch.setattr(api, 'get_orchestrator', lambda: orch)
    monkeypatch.setattr(api, 'QueryDecomposer', factory)
    monkeypatch.setattr(api, 'scope_safety_gate', gate)
    return planner, orch, gate, factory


def request(**kwargs):
    return json.loads(asyncio.run(api.chat_endpoint(api.ChatRequest(**kwargs))).body)


def test_round_trip(monkeypatch):
    first, second = plan(True), plan(False, True)
    planner, orch, gate, factory = setup(monkeypatch, [first, second], [dict(answer=first['clarification_question'], route='clarification', execution_status='CLARIFICATION_REQUIRED', clarification_question=first['clarification_question']), dict(answer='Kết quả', route='fast_track', execution_status='COMPLETED', intent_results=[{'intent_id':'i1','status':'success'}])])
    a = request(message=first['original_query'])
    assert a['plannerState']['pending']['active']
    assert a['message']['clarification']['questions'][0]['question'] == first['clarification_question']
    assert a['message']['clarification']['questions'][0]['id'] == 'i1'
    b = request(message=first['original_query'], userAnswer='168/2025/NĐ-CP', conversationContext=a['conversationContext'], plannerState=a['plannerState'], queryTime='2026-11-30')
    args = planner.plan.call_args.args
    assert args[1]['pending']['active'] and args[1]['planner_state'] == a['plannerState']
    assert args[2] == '168/2025/NĐ-CP'
    assert orch.run.call_args.kwargs['conversation_state'] == args[1]
    assert orch.run.call_args.kwargs['query_time'] == '2026-11-30'
    assert gate.call_args.args[1] is orch.legal.store
    assert factory.call_args.kwargs['llm'] is orch.legal.llm
    assert not b['plannerState']['pending']['active']
    assert b['conversationContext']['session_id'] == a['conversationContext']['session_id']
    assert b['conversationContext']['turns'][-2]['content'] == '168/2025/NĐ-CP'
    assert b['conversationContext']['intent_results'][0]['status'] == 'success'
    assert planner.plan.call_count == 2


def test_invalid_plan_stops_execution(monkeypatch):
    _, orch, gate, _ = setup(monkeypatch, [{'planner_contract':'unified_v1','planner_error':'invalid_contract'}], [])
    with pytest.raises(HTTPException) as e:
        request(message='q')
    assert e.value.status_code == 502
    gate.assert_not_called()
    orch.run.assert_not_called()


def test_execution_failure_is_not_success(monkeypatch):
    setup(monkeypatch, [plan()], [{'execution_status':'FAILED','route':'error','answer':'internal secret'}])
    with pytest.raises(HTTPException) as e:
        request(message='q')
    assert e.value.status_code == 500 and 'internal secret' not in str(e.value.detail)


def test_invalid_state_rejected(monkeypatch):
    planner, _, _, _ = setup(monkeypatch, [], [])
    with pytest.raises(HTTPException) as e:
        request(message='q', plannerState={'schema_version':1,'pending':[]})
    assert e.value.status_code == 422
    planner.plan.assert_not_called()


def test_legacy_context_and_history_bound():
    assert api.build_conversation_context('old', None)['legacy_context'] == 'old'
    assert len(api.build_conversation_context({'turns':[{'role':'user'}]*30}, None)['turns']) == 20
    assert api.build_conversation_context(42, None) == {'turns':[]}


def test_composition_root(monkeypatch):
    from agents import llm
    from agents import LegalRetrieval, WebSearchAgent
    from retrieval import vector_store
    shared, store = object(), object()
    get = Mock(return_value=shared)
    make_store = Mock(return_value=store)
    legal = SimpleNamespace(llm=shared, store=store)
    make_legal = Mock(return_value=legal)
    monkeypatch.setattr(api, '_orchestrator', None)
    monkeypatch.setattr(api, '_init_error', None)
    monkeypatch.setattr(llm, 'get_llm', get)
    monkeypatch.setattr(vector_store, 'VectorStore', make_store)
    monkeypatch.setattr(LegalRetrieval, 'LegalRetrievalAgent', make_legal)
    monkeypatch.setattr(WebSearchAgent, 'WebSearchAgent', Mock(return_value=object()))
    a = api.get_orchestrator()
    assert api.get_orchestrator() is a
    get.assert_called_once_with()
    make_store.assert_called_once_with(processed_root=api.ROOT_DIR/'data'/'processed', index_root=api.ROOT_DIR/'data'/'vector_db')
    make_legal.assert_called_once_with(store=store, llm=shared)
    WebSearchAgent.WebSearchAgent.assert_called_once_with()


def test_live_runtime_trace(monkeypatch):
    monkeypatch.setenv('AGENTLAW_RUNTIME_TRACE', '1')
    setup(monkeypatch, [plan()], [dict(answer='Kết quả', route='fast_track', execution_status='COMPLETED', intent_results=[])])
    out = request(message='q')
    assert out['runtimeDebug']['orchestrator']['route'] == 'fast_track'
    events = {e['kind']: e for e in out['runtimeTrace']['events']}
    assert {'planner', 'safety_gate', 'orchestrator', 'api_mapping', 'logical_model_budget'} <= events.keys()
    assert events['planner']['inclusive_ms'] >= 0
