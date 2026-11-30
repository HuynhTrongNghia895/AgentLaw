"""Offline tests of the integrated optimization. No API, GPU or database required."""
import asyncio
import json
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agents.GroundedSynthesis import build_input, build_prompt
from agents.KgAccess import KgAccess
from agents.LegalSourceExtractor import extract_legal_evidence
from agents.QueryDecomposer import QueryDecomposer
from agents.llm import ProviderError
from agents.planner_skills import available_document_numbers, build_planner_prompt
from graph.kg.loader import KgDocument, KgNode
from test_pipeline_b08 import DOC, NODE, setup, plan, intent, request
import api_server as api


def test_registry_numbers_only_and_refresh(tmp_path, monkeypatch):
    from graph.kg import config
    registry = tmp_path / 'DocumentRegistry.csv'
    registry.write_text('so_hieu,ghi_chu\n123/2025/NĐ-CP,PRIVATE_METADATA\n123/2025/NĐ-CP,duplicate\n', encoding='utf-8-sig')
    monkeypatch.setattr(config, 'REGISTRY_CSV', registry)
    assert available_document_numbers() == (DOC,)
    prompt = build_planner_prompt({}, 'Tên luật tự nhiên')
    assert DOC in prompt and 'PRIVATE_METADATA' not in prompt
    registry.write_text('so_hieu\n59/2020/QH14\n', encoding='utf-8')
    assert available_document_numbers() == ('59/2020/QH14',)
    registry.unlink()
    assert available_document_numbers() == ()


def test_direct_document_and_point_lookup(monkeypatch):
    _, kg, _, _, _, _ = setup(monkeypatch, [])
    point = NODE+'_K1_Pa'
    kg._graph.nodes[point] = KgNode(node_id=point, so_hieu=DOC, kind='point', dieu='1', khoan='1', diem='a', text='Synthetic point')
    kg.all_nodes = Mock(side_effect=AssertionError('no full scan'))
    d = kg.resolve_anchor({'documents':[{'number':DOC}], 'provisions':[]})
    assert d['verified'] and d['node_ids']==['DOC_'+DOC]
    assert d['primary_evidence'][0].metadata['document_metadata_only']
    p = kg.resolve_anchor({'documents':[{'number':DOC}], 'provisions':[{'article':'1','clause':'1','point':'a'}]})
    assert p['verified'] and p['node_ids']==[point]
    assert not kg.resolve_anchor({'documents':[{'number':DOC}], 'provisions':[{'article':'2'}]})['verified']
    assert not kg.resolve_anchor({'documents':[{'number':'missing'}]})['verified']
    kg.all_nodes.assert_not_called()










def test_required_web_overlaps_internal_and_does_not_repeat(monkeypatch):
    p = intent('a', requires_freshness=True, temporal_mode='current_status', anchor_candidates={'documents':[{'number':DOC}], 'provisions':[]})
    _, _, store, rerank, web, orch = setup(monkeypatch,[plan(p)])
    barrier = threading.Barrier(2)
    original = orch._run_internal
    response = web.run.return_value
    def internal(state):
        barrier.wait(timeout=4)
        return original(state)
    def fetch(query):
        barrier.wait(timeout=4)
        return response
    monkeypatch.setattr(orch,'_run_internal',internal)
    web.run.side_effect=fetch
    out=request(message='q')
    assert out['message']['content']
    web.run.assert_called_once()
    store.search.assert_not_called();rerank.assert_not_called()


def test_provider_failure_trace_preserves_http_contract(monkeypatch):
    monkeypatch.setenv('AGENTLAW_RUNTIME_TRACE','1')
    llm, _, _, _, _, _ = setup(monkeypatch,[])
    llm.complete=Mock(side_effect=ProviderError('fixture',503))
    with pytest.raises(api.TracedHTTPException) as exc:
        request(message='q')
    assert exc.value.status_code==503 and isinstance(exc.value.detail,str)
    diagnostics=exc.value.diagnostics
    assert diagnostics['error_type']=='provider_error'
    assert any(e['kind']=='planner_input' for e in diagnostics['runtimeTrace']['events'])
    assert any(e['kind']=='api_failure' for e in diagnostics['runtimeTrace']['events'])


def test_runner_detects_wrong_gpu_and_route():
    from evaluation.live_api_runner import inspect_execution
    row={'scenario_id':'B01','http_status':200,'response':{'runtimeTrace':{'events':[{'kind':'planner_raw'},{'kind':'reranker','device':'cpu'}]},'runtimeDebug':{'orchestrator':{'route':'retrieval'}}}}
    checks={c['name']:c['status'] for c in inspect_execution(row)}
    assert checks['expected_route']=='fail' and checks['gpu_reranker']=='fail'
