"""Offline regressions for compact Planner and device configuration."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from agents.QueryDecomposer import QueryDecomposer
from agents.planner_skills import expand_compact_plan, normalize_planner_output, validate_planner_output
from retrieval import Reranker, embedder


def compact(*intents, interaction='NORMAL_QUERY'):
    return {'schema':'compact_v1','interaction_type':interaction,'intents':list(intents)}


def intent(iid='i1', pending=False, **kw):
    return dict(intent_id=iid, original_query='Câu hỏi '+iid, scope='IN_DOMAIN',
                query_status='NEEDS_CLARIFICATION' if pending else 'READY',
                clarification_question='Vấn đề cụ thể nào?' if pending else '', **kw)


def test_compact_grouping():
    p = normalize_planner_output(expand_compact_plan(compact(intent('a',True),intent('b',True),intent('c')), 'gốc'))
    assert validate_planner_output(p)[0]
    assert p['needs_clarification'] and p['original_query']=='gốc'
    assert len(p['intents'])==3
    assert not p['intents'][2]['needs_clarification']


def test_capability_contract():
    p = normalize_planner_output(expand_compact_plan(compact(interaction='CAPABILITY_QUERY'), 'Bạn hỗ trợ gì?'))
    assert validate_planner_output(p)[0] and p['scope']=='NOT_APPLICABLE'
    assert p['intents']==[]


def test_compact_rejects_bad_state():
    with pytest.raises(ValueError):
        expand_compact_plan(compact(dict(intent_id='a',original_query='x',scope='x',query_status='READY')), 'x')
    with pytest.raises(ValueError):
        expand_compact_plan(compact(intent(),interaction='GREETING'), 'x')


def test_pending_dates_preserved_or_rejected():
    old = intent(pending=True, anchor_candidates={'documents':[],'provisions':[],'dates':['22/07/2026','23/07/2026']})
    state = {'pending':{'active':True,'original_question':'So sánh hai ngày'},'intents':[old]}
    llm=Mock(); llm.name='fixture'
    llm.complete.return_value=json.dumps(compact(intent(pending=True),interaction='CLARIFICATION_RESPONSE'))
    result=QueryDecomposer(llm=llm).plan('So sánh hai ngày',state,'Doanh nghiệp')
    assert result['planner_error']=='invalid_contract'
    assert 'clarification_lost_temporal_anchors' in result['planner_errors']
    llm.complete.return_value=json.dumps(compact(old,interaction='CLARIFICATION_RESPONSE'))
    result=QueryDecomposer(llm=llm).plan('So sánh hai ngày',state,'Doanh nghiệp')
    assert result['planned'] and result['needs_clarification']
    assert result['intents'][0]['anchor_candidates']['dates']==old['anchor_candidates']['dates']


def test_device_configuration(monkeypatch):
    cuda=SimpleNamespace(is_available=lambda:True,synchronize=Mock())
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(cuda=cuda))
    monkeypatch.setenv('LEXASK_RERANK_DEVICE','cuda:0')
    monkeypatch.delenv('LEXASK_RERANK_FP16',raising=False)
    monkeypatch.delenv('LEXASK_RERANK_BATCH_SIZE',raising=False)
    factory=Mock(); factory.return_value.compute_score.return_value=[0.1,0.9]
    efactory=Mock()
    monkeypatch.setitem(sys.modules,'FlagEmbedding',SimpleNamespace(FlagReranker=factory,BGEM3FlagModel=efactory))
    monkeypatch.setattr(Reranker,'_model_cache',{})
    monkeypatch.setattr(embedder,'_MODEL_CACHE',{})
    result=Reranker.rerank('q',[{'text':'a'},{'text':'b'}],2)
    assert result[0]['text']=='b'
    assert factory.call_args.kwargs=={'use_fp16':True,'devices':['cuda:0']}
    assert factory.return_value.compute_score.call_args.kwargs['batch_size']==4
    cuda.synchronize.assert_called_once()
    embedder._load_model()
    assert efactory.call_args.kwargs['devices']==['cpu']
    monkeypatch.setenv('LEXASK_RERANK_DEVICE','cpu')
    assert Reranker._settings()==('cpu',False,16)


def test_explicit_cuda_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False)))
    monkeypatch.setenv('LEXASK_RERANK_DEVICE','cuda:0')
    with pytest.raises(RuntimeError): Reranker._settings()


def test_invalid_score_count():
    model=Mock(); model.compute_score.return_value=[.5]
    with pytest.raises(ValueError): Reranker.rerank('q',[{'text':'a'},{'text':'b'}],2,model=model)


def test_pending_partial_date_loss_and_explicit_revision():
    old = intent(pending=True, temporal_mode='compare_versions', requires_freshness=True,
                 anchor_candidates={'dates':['22/07/2026','23/07/2026']})
    state={'pending':{'active':True,'original_question':'So sánh hai ngày'},'intents':[old]}
    llm=Mock(); llm.name='fixture'
    new={**old,'anchor_candidates':{'dates':['2026-07-22']}}
    llm.complete.return_value=json.dumps(compact(new,interaction='CLARIFICATION_RESPONSE'))
    result=QueryDecomposer(llm=llm).plan('So sánh hai ngày',state,'Doanh nghiệp')
    assert 'clarification_lost_temporal_anchors' in result['planner_errors']
    new['anchor_candidates']['dates'].append('2026-07-23')
    llm.complete.return_value=json.dumps(compact(new,interaction='CLARIFICATION_RESPONSE'))
    assert QueryDecomposer(llm=llm).plan('So sánh hai ngày',state,'Doanh nghiệp')['planned']
    new['anchor_candidates']['dates']=['2026-07-24','2026-07-25']
    new['temporal_constraint_revised']=True
    llm.complete.return_value=json.dumps(compact(new,interaction='CLARIFICATION_RESPONSE'))
    result=QueryDecomposer(llm=llm).plan('So sánh hai ngày',state,'Đổi sang 24 và 25/07/2026')
    assert result['planned'] and 'temporal_constraint_revised' not in result['intents'][0]


def test_pending_addition_must_be_explicit():
    old=intent('a',True)
    state={'pending':{'active':True,'original_question':'Câu hỏi cũ'},'intents':[old]}
    llm=Mock();llm.name='fixture'
    raw=compact(old,intent('b'),interaction='CLARIFICATION_RESPONSE')
    llm.complete.return_value=json.dumps(raw)
    assert not QueryDecomposer(llm=llm).plan('Câu hỏi cũ',state,'Thêm một yêu cầu')['planned']
    raw['pending_action']='ADD_INTENTS'
    llm.complete.return_value=json.dumps(raw)
    result=QueryDecomposer(llm=llm).plan('Câu hỏi cũ',state,'Thêm một yêu cầu')
    assert result['planned'] and result['needs_clarification'] and len(result['intents'])==2


def test_ready_missing_scope_rejected():
    p=normalize_planner_output(expand_compact_plan(compact(intent(missing_scope=['đối tượng so sánh'])),'q'))
    assert 'intent_ready_with_missing_scope' in validate_planner_output(p)[1]


def test_nonlegal_turn_preserves_context():
    from api_server import build_next_planner_state
    previous={'pending':{'active':False},'legal_context':{'subject':'Hộ kinh doanh'},'intents':[intent()], 'original_query':'old','resolved_query':'old'}
    result=build_next_planner_state(previous,{'interaction_type':'THANKS','intents':[]},{'route':'interaction'})
    assert result['legal_context']==previous['legal_context'] and result['intents']==previous['intents']
    assert not result['pending']['active']


def _relation_record():
    return {'intent_id':'a','resolved_query':'fixture','internal_result':{'retrieval_quality':'ranked'},
            'primary_evidence':[{'intent_id':'a','evidence_id':'p1','node_id':'n1','text':'blocked text','relation_lookup_status':'completed'},
                                {'intent_id':'a','evidence_id':'p2','node_id':'n2','text':'independent text','relation_lookup_status':'completed'}],
            'legal_context':[{'intent_id':'a','evidence_id':'r1','node_id':'n3','relation':{'direction':'incoming'},'relation_type':'AMENDS','relation_effective_date':None,'primary_node_ids':['n1'],'text':'amendment fixture'}]}








def test_parallel_intents_preserve_order_and_isolate_error():
    import threading
    from agents.LegalRetrieval import LegalRetrievalAgent, REQUIRED_PAYLOAD_FIELDS
    agent=LegalRetrievalAgent(kg=Mock(),use_graphiti=False);agent.intent_workers=2
    barrier=threading.Barrier(2)
    def execute(payload,**kwargs):
        barrier.wait(timeout=5)
        if payload['intent_id']=='b': raise RuntimeError('fixture')
        return [{'node_id':'n','intent_id':'a'}],[], 'retrieval',[], 'ranked'
    agent._retrieve_one=execute
    payloads=[{**dict.fromkeys(REQUIRED_PAYLOAD_FIELDS),'intent_id':iid,'execution_eligibility':True,'lane_decision':{'route':'retrieval'}} for iid in ('a','b')]
    result=agent.answer(canonical_payloads=payloads)
    assert [(x['intent_id'],x['status']) for x in result.metadata['per_intent']]==[('a','SUCCESS'),('b','ERROR')]
    assert result.primary_evidence[0]['intent_id']=='a'


def test_web_identical_query_is_reused_but_evidence_is_independent(monkeypatch):
    from agents.Orchestrator import Orchestrator, OrchestratorState
    from agents.WebSearchAgent import WebResult
    web = Mock()
    web.run.return_value = WebResult(available=True, sources=[{
        'evidence_id': 'w',
        'url': 'https://vbpl.vn/fixture',
        'admissibility_status': 'admissible',
        'relevance_status': 'RELEVANT',
        'support_status': 'supported',
        'primary_eligible': True,
        'full_text_fetched': True,
        'legal_extraction': {'source_document_identity_verified': True},
        'source_sha256': 'a' * 64,
    }])
    orch=Orchestrator(legal=Mock(),web=web)
    monkeypatch.setattr(orch,'_web_targets',lambda state:[('a','same'),('b','same')])
    state=OrchestratorState(intent_results=[{'intent_id':'a'},{'intent_id':'b'}]);orch._run_web(state)
    web.run.assert_called_once_with('same')
    a,b=[x['web_sources'][0] for x in state.intent_results]
    assert a['evidence_id']!=b['evidence_id'] and a['intent_id']=='a' and b['intent_id']=='b'


def test_temporal_mode_and_relation_gap_drive_web_policy():
    from agents.Orchestrator import Orchestrator, OrchestratorState
    row=_relation_record();row.update(execution_eligible=True,query_status='READY',temporal_mode='compare_versions')
    decision=Orchestrator._web_decisions(OrchestratorState(intent_results=[row]))[0]
    assert decision['web_decision']=='WEB_REQUIRED'
    row.pop('temporal_mode');row['primary_evidence'].pop()
    decision=Orchestrator._web_decisions(OrchestratorState(intent_results=[row]))[0]
    assert decision['web_decision']=='WEB_ELIGIBLE'


def test_runtime_trace_union_of_overlapping_child_intervals(monkeypatch):
    from agents import tracing
    clock=[0.0];monkeypatch.setattr(tracing.time,'perf_counter',lambda:clock[0])
    trace=tracing.RuntimeTrace('fixture',started_at=0);token=tracing.set_runtime_trace(trace)
    try:
        with tracing.RuntimeStage('parent'):
            clock[0]=5.0;trace.event('reranker',duration_ms=4000)
            clock[0]=6.0;trace.event('neo4j_query',duration_ms=4000)
            clock[0]=7.0
    finally: tracing.reset_runtime_trace(token)
    parent=trace.events[-1]
    assert parent['inclusive_ms']==7000 and parent['exclusive_ms']==2000


def test_provider_nonretryable_http_is_not_retried(monkeypatch):
    import io, urllib.error
    from agents import llm, tracing
    backend=llm.OpenAICompatibleLLM(api_key='fixture',max_retries=2)
    call=Mock(side_effect=urllib.error.HTTPError('https://example.invalid',422,'invalid',{},io.BytesIO(b'bad')))
    monkeypatch.setattr(llm.urllib.request,'urlopen',call)
    trace=tracing.RuntimeTrace('fixture');token=tracing.set_runtime_trace(trace)
    try:
        with pytest.raises(llm.LLMError): backend.complete('fixture')
    finally: tracing.reset_runtime_trace(token)
    call.assert_called_once()
    assert trace.events[-1]['retry_count']==0
