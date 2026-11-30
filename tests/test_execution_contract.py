"""Focused source and execution contracts; synthetic source checks are not live legal validation."""
from pathlib import Path
import sys, json, hashlib, copy, asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import api_server as api
from agents.Orchestrator import Orchestrator, OrchestratorState
from agents.KgAccess import KgAccess
from agents.LegalSourceExtractor import extract_legal_evidence, html_to_text, entry_date_evidence, relation_entry_date
from agents.LegalIdentity import document_title_matches
from agents.WebSearchAgent import WebSearchAgent, WebResult, WebSource, document_url_key
from agents.WebQueryBuilder import build_web_queries, requested_days
from agents.TemporalResolution import compare_sources
from agents.GroundedSynthesis import build_input, build_prompt, validate_output
from agents.llm import OpenAICompatibleLLM
from graph.kg.loader import KgDocument
from evaluation import live_api_runner as runner
from test_pipeline_b08 import setup, plan, intent, request
ROOT=Path(__file__).resolve().parents[1]
DOC='123/2025/NĐ-CP'
OLD='1/2024/NĐ-CP'
URL='https://vbpl.vn/fixture'


def record(*, point='b', dates=None, semantic=False):
    return {'intent_id':'i','temporal_mode':'compare_versions','original_query':'Hồ sơ đăng ký','resolved_query':'Hồ sơ đăng ký', 'query_time':'2026-11-30',
        'anchor_candidates':{'documents':[] if semantic else [{'number':DOC}], 'provisions':[] if semantic else [{'article':'4','clause':'1','point':point}], 'dates':dates or ['30/06/2025','01/07/2025']},
        'primary_evidence':[{'intent_id':'i','evidence_id':'p','node_id':'node','so_hieu':DOC,'dieu':'4','khoan':'1','point':'b','text':'b) Hồ sơ B.'}], 'internal_result':{'retrieval_quality':'ranked'},'legal_context':[]}


def source(text, *, number=DOC, title=None, url=URL, official=True):
    ext=extract_legal_evidence(text,title=title or number,url=url,official=official,full_text=True)
    return {'intent_id':'i','evidence_id':'w','url':url,'title':title or number,'source_text':text,'source_sha256':hashlib.sha256(text.encode()).hexdigest(),'legal_extraction':ext,'primary_eligible':official,'full_text_fetched':True,'admissibility_status':'admissible','relevance_status':'RELEVANT','support_status':'supported','fetched_at':datetime.now(timezone.utc).isoformat()}


def test_html_strips_nonlegal_script_and_navigation():
    t=html_to_text('<nav>NAVIGATION_NOISE</nav><p>Luật</p><script>window.weather="WEATHER_NOISE"</script><footer>FOOTER_NOISE</footer>')
    assert 'Luật' in t and all(x not in t for x in ('NAVIGATION_NOISE','WEATHER_NOISE','FOOTER_NOISE'))


def test_metadata_date_and_identity():
    t=f'{DOC}\nNgày có hiệu lực\n01-07-2025\nTình trạng hiệu lực\nCòn hiệu lực'
    ext=source(t)['legal_extraction']
    assert ext['document_entry_date_verified'] and ext['effective_date']=='2025-07-01' and ext['document_effective_status']=='in_force'
    assert not source(t,title='Tin tức về '+DOC)['legal_extraction']['source_document_identity_verified']


@pytest.mark.parametrize('operation,scope',[('Sửa đổi','point_amended'),('Bãi bỏ','point_repealed'),('Bổ sung','point_added')])
def test_web_point_scope_never_widens(operation,scope):
    t=f'{DOC}\nĐiều 1. {operation} điểm b khoản 2 Điều 4 của Nghị định {OLD}.\nĐiều 2. Nghị định này có hiệu lực từ ngày 01/07/2025.'
    rel=source(t)['legal_extraction']['relations'][0]
    assert rel['status']=='verified'
    assert all(p.get('point')=='b' and p['clause']=='2' and p['scope']==scope for p in rel['affected_provisions'])


def test_compound_point_list_not_verified_as_whole_clause():
    t=f'{DOC}\nĐiều 1. Bãi bỏ điểm a, b khoản 2 Điều 4 của Nghị định {OLD}.\nĐiều 2. Nghị định này có hiệu lực từ ngày 01/07/2025.'
    assert all(r['status']!='verified' for r in source(t)['legal_extraction']['relations'])


def test_identity_exact_name_not_amending_title():
    assert document_title_matches('Luật Doanh nghiệp 2020','DOANH NGHIỆP','59/2020/QH14','Luật')
    assert document_title_matches('Luật Doanh nghiệp 2020','Luật số 59/2020/QH14 của Quốc hội: Luật Doanh nghiệp','59/2020/QH14')
    assert not document_title_matches('Luật Doanh nghiệp','Luật sửa đổi, bổ sung Luật Doanh nghiệp','59/2020/QH14')
    assert not document_title_matches('Luật Doanh nghiệp 2021','Luật Doanh nghiệp','59/2020/QH14')


def test_named_anchor_mismatch_and_unverified():
    kg=KgAccess(use_neo4j=False);kg._graph=SimpleNamespace(docs={DOC:KgDocument(so_hieu=DOC,document_title='Tên khác')},nodes={});kg._registry={};kg._children={}
    anchors={'documents':[{'number':DOC,'name':'Tên cần tìm'}]}
    assert kg.resolve_anchor(anchors)['reason']=='document_name_mismatch'
    kg._graph.docs[DOC].document_title=''
    assert kg.resolve_anchor(anchors)['reason']=='document_name_unverified'


def test_warmup_config_and_failure(monkeypatch):
    from retrieval import embedder,Reranker
    embed=Mock();rank=Mock(side_effect=RuntimeError('fixture'))
    monkeypatch.setattr(embedder,'embed_query',embed);monkeypatch.setattr(Reranker,'rerank',rank)
    monkeypatch.setattr(api,'_warmup_state',{})
    monkeypatch.setenv('LEXASK_WARMUP_EMBEDDING','1');monkeypatch.setenv('LEXASK_WARMUP_RERANKER','1')
    api.warmup_models()
    assert api._warmup_state=={'embedding':'ready','reranker':'failed'}
    assert embed.call_count==rank.call_count==1


def test_runner_resume_preserves_pending_state(tmp_path):
    a={'repeat':1,'scenario_id':'C','turn_id':'C-T1','http_status':200,'request':{'message':'q','userAnswer':'','conversationContext':None,'plannerState':None},'response':{'message':{'clarification':{'status':'pending'}},'conversationContext':{'c':1},'plannerState':{'p':1}}}
    b={'repeat':1,'scenario_id':'C','turn_id':'C-T2','http_status':503,'request':{'message':'q','userAnswer':'a','conversationContext':{'c':1},'plannerState':{'p':1}}}
    path=tmp_path/'run.jsonl';path.write_text('\n'.join(map(json.dumps,[a,b]))+'\n')
    assert runner.resume_prefix(runner.load_resume(path),1,'C',['q','a'])==(2,{'c':1},{'p':1},'q',True)
    before=path.read_bytes();runner.load_resume(path);assert before==path.read_bytes()


def test_runner_failed_invariant_not_resumed_as_success():
    row={'http_status':200,'request':{'message':'q','userAnswer':'','conversationContext':None,'plannerState':None},'response':{'message':{}},'checks':[{'status':'fail'}]}
    assert runner.resume_prefix({(1,'C','C-T1'):row},1,'C',['q'])[0]==1


def test_empty_claims_not_observed():
    row={'http_status':200,'response':{'runtimeTrace':{'events':[{'kind':'planner_raw'}]},'runtimeDebug':{'orchestrator':{'intent_results':[{'intent_id':'a','evidence_status':'temporal_unverified','claims':[]}]}}}}
    checks={c['name']:c['status'] for c in runner.inspect_execution(row)}
    assert checks['citation_scope:a']=='not_observed'


@pytest.mark.parametrize('verb',['Không bãi bỏ','Đề nghị bãi bỏ','Dự kiến bãi bỏ','Có thể bãi bỏ','Không sửa đổi'])
def test_nonoperative_not_verified(verb):
    w=source(f'{DOC}\nĐiều 1. {verb} điểm b khoản 1 Điều 4 của Nghị định {OLD}.\nĐiều 2. Nghị định này có hiệu lực từ ngày 01/07/2025.')
    assert not any(r['status']=='verified' for r in w['legal_extraction']['relations'])


@pytest.mark.parametrize('verb,scope',[('Sửa đổi, bổ sung','clause_amended'),('Sửa đổi và bổ sung',None),('Bổ sung','clause_added')])
def test_amend_add_distinct(verb,scope):
    w=source(f'{DOC}\nĐiều 1. {verb} khoản 2 Điều 4 của Nghị định {OLD}.\nĐiều 2. Nghị định này có hiệu lực từ ngày 01/07/2025.')
    verified=[p for r in w['legal_extraction']['relations'] if r['status']=='verified' for p in r['affected_provisions']]
    if scope: assert [p['scope'] for p in verified]==[scope]
    else: assert not verified or all(p['scope']=='clause_amended' for p in verified)


def test_separate_entry_dates_are_not_global():
    t=f'{DOC}\nĐiều 1. Sửa đổi khoản 2 Điều 4 của Nghị định {OLD}.\nĐiều 2. Bãi bỏ điểm b khoản 1 Điều 5 của Nghị định {OLD}.\nĐiều 3. Hiệu lực thi hành\n1. Nghị định này có hiệu lực từ ngày 01/07/2025.\n2. Điều 2 của Nghị định này có hiệu lực từ ngày 01/09/2025.'
    w=source(t);rels=[r['verified_relationship'] for r in w['legal_extraction']['relations'] if r['status']=='verified']
    assert {(r['relation_type'],r['effective_date']) for r in rels}=={('AMENDS','2025-07-01'),('REPEALS','2025-09-01')}


@pytest.mark.parametrize('tail',[' nếu có quyết định của cơ quan có thẩm quyền.',' trừ trường hợp quy định tại khoản 2.',' với điều kiện được phê duyệt.'])
def test_conditional_entry_not_verified(tail):
    t=f'{DOC}\nĐiều 1. Bãi bỏ khoản 2 Điều 4 của Nghị định {OLD}.\nĐiều 2. Nghị định này có hiệu lực từ ngày 01/07/2025{tail}'
    ext=source(t)['legal_extraction']; assert not ext['document_entry_date_verified']
    assert not any(r['status']=='verified' for r in ext['relations'])


def test_docid_dedup_across_navigation_and_domain():
    a='https://vanban.chinhphu.vn/?pageid=1&docid=214562';b='https://chinhphu.vn/?docid=214562&pageid=2'
    assert document_url_key(a)==document_url_key(b)
    assert document_url_key(a)!=document_url_key(b.replace('214562','214563'))
    assert document_url_key(a)!=document_url_key('https://chinhphu.vn.bad.test/?docid=214562')


def test_news_and_wrong_identity_not_authoritative():
    t=f'{OLD}\nĐiều 4. Có nhắc tới Nghị định {DOC}.\nNgày hiệu lực: 01/07/2025'
    w=source(t,title=DOC,url='https://vanban.chinhphu.vn/?docid=1')
    assert not w['legal_extraction']['source_document_identity_verified']


def test_runner_outcomes_and_provider_classification():
    row={'http_status':200,'response':{'message':{},'runtimeDebug':{'orchestrator':{'intent_results':[{'evidence_status':'temporal_unverified','claims':[]}]}}}}
    assert runner.answer_outcome(row)=='abstained'
    rs=row['response']['runtimeDebug']['orchestrator']['intent_results'];rs.append({'evidence_status':'answered','claims':[{}]})
    assert runner.answer_outcome(row)=='partial'
    rs.pop(0);assert runner.answer_outcome(row)=='answered'
    rs[0]['resolution']={'partial_temporal':True};assert runner.answer_outcome(row)=='partial'
    assert runner.is_provider_error({'http_status':502,'error_type':'provider_error'})
    assert not runner.is_provider_error({'http_status':502,'error_type':'other'})


def test_resume_fingerprint_rejects_mixed_source():
    rows={(1,'A','A-T1'):{'runtime_fingerprint':'a'}}
    runner.validate_resume_fingerprint(rows,'a')
    for fp in (None,'b'):
        with pytest.raises(ValueError):runner.validate_resume_fingerprint(rows,fp)
    with pytest.raises(ValueError):runner.validate_resume_fingerprint({(1,'A','A-T1'):{}},'a')


@pytest.fixture(scope='module')
def real_kg():
    if not (ROOT/'data'/'metadata'/'DocumentRegistry.csv').is_file():
        pytest.skip('real corpus not present')
    return KgAccess(use_neo4j=False)


def test_real_household_registration_exact_provisions(real_kg):
    # Ground truth coordinates from the supplied processed Nghị định 168.
    expected={('99','2'):'Giấy đề nghị đăng ký hộ kinh doanh',
              ('99','1'):'Cơ quan đăng ký kinh doanh cấp xã',
              ('99','3'):'03 ngày làm việc'}
    for (article,clause),phrase in expected.items():
        got=real_kg.resolve_anchor({'documents':[{'number':'168/2025/NĐ-CP'}], 'provisions':[{'article':article,'clause':clause}]})
        assert got['verified'] and len(got['primary_evidence'])==1
        ev=got['primary_evidence'][0]
        assert phrase.casefold() in ev.text.casefold()
        assert ev.node_id.endswith(f'_D{article}_K{clause}')
    assert len(real_kg.registry())==22


def test_weather_scope_refusal_names_actual_question(monkeypatch):
    p=intent('a',anchor=False,scope='OUT_OF_DOMAIN',original_query='Thời tiết hôm nay thế nào?',resolved_query='Thời tiết hôm nay thế nào?',domain=None,intent_type='other')
    pp=plan(p);pp['scope']='OUT_OF_DOMAIN'
    llm,_,store,rerank,web,_=setup(monkeypatch,[pp])
    result=request(message=p['original_query'])
    text=result['message']['content']
    assert 'Thời tiết hôm nay' in text and 'ngoài phạm vi' in text
    store.search.assert_not_called();rerank.assert_not_called();web.run.assert_not_called()
    assert llm.calls==['unified_planner']


def test_temperature_payload_is_purpose_specific():
    llm=OpenAICompatibleLLM(api_key='fixture')
    llm.set_purpose('unified_planner');assert llm._payload('q')['temperature']==0
    llm.set_purpose('synthesis');assert llm._payload('q')['temperature']==0.2



def web_candidate(url, *, title=DOC):
    return {"url": url, "title": title, "content": f"Điều 4. Hồ sơ đăng ký theo {DOC}."}


def test_web_search_restricts_domains_before_fetch_and_prioritizes_official():
    fetch = Mock(return_value=f"{DOC}\nĐiều 4. Hồ sơ đăng ký.")
    agent = WebSearchAgent(api_key="fixture", source_fetcher=fetch)
    agent._client = Mock()
    agent._client.search.return_value = {"results": [
        web_candidate("https://baochinhphu.vn/ho-so"),
        web_candidate("https://news.chinhphu.vn/ho-so"),
        web_candidate("https://example.org/ho-so"),
        web_candidate("https://thuvienphapluat.vn/van-ban/ho-so.aspx"),
        web_candidate(URL),
    ]}
    result = agent.run(f"Điều 4 {DOC}")
    assert [w.url for w in result.sources if w.is_admissible()] == [URL]
    agent._client.search.assert_called_once()
    args = agent._client.search.call_args.kwargs
    assert args["include_domains_mode"] == "restrict"
    assert args["include_domains"] == ["vbpl.vn", "vanban.chinhphu.vn", "congbao.chinhphu.vn"]
    fetch.assert_called_once_with(URL)


def test_web_fallback_fetches_only_text_of_legal_document():
    copy_url = "https://thuvienphapluat.vn/van-ban/ho-so.aspx"
    fetch = Mock(side_effect=[
        f"{DOC}\nĐiều 2. Có đề cập Điều 4 ở chỗ khác.",
        f"{DOC}\nĐiều 4. Hồ sơ đăng ký.\nNgày có hiệu lực\n01/07/2025",
    ])
    agent = WebSearchAgent(api_key="fixture", source_fetcher=fetch)
    agent._client = Mock()
    agent._client.search.side_effect = [
        {"results": [web_candidate(URL)]},
        {"results": [web_candidate("https://thuvienphapluat.vn/phap-luat/ho-so.html"),
                     web_candidate(copy_url)]},
    ]
    result = agent.run(f"Điều 4 {DOC}")
    assert result.sources[0].reject_reason == "anchor_or_provision_mismatch"
    copy = result.sources[1]
    assert copy.url == copy_url and copy.is_admissible()
    assert copy.source_role == "LEGAL_TEXT_COPY"
    assert not copy.legal_extraction["document_entry_date_verified"]
    assert agent._client.search.call_args.kwargs["include_domains"] == ["thuvienphapluat.vn"]
    assert [call.args[0] for call in fetch.call_args_list] == [URL, copy_url]


def test_redirect_is_checked_before_following_and_again_before_reading(monkeypatch):
    from urllib.request import Request
    from agents import WebSearchAgent as web_module

    blocker = web_module._LegalRedirectHandler({"vbpl.vn"})
    req = Request(URL)
    with pytest.raises(ValueError, match="redirect"):
        blocker.redirect_request(req, None, 302, "", {}, "https://example.org/outside")
    assert blocker.redirect_request(req, None, 302, "", {}, "https://vbpl.vn/document").full_url == "https://vbpl.vn/document"

    response = Mock()
    response.geturl.return_value = "https://news.chinhphu.vn/ho-so"
    opener = MagicMock()
    opener.open.return_value.__enter__.return_value = response
    monkeypatch.setattr(web_module, "build_opener", Mock(return_value=opener))
    with pytest.raises(ValueError, match="redirect"):
        WebSearchAgent(api_key="fixture")._fetch_source_text(URL)
    response.read.assert_not_called()


def test_rejected_web_source_keeps_internal_evidence_and_verification_notice():
    r = record()
    r.update(temporal_mode="none", web_decision="WEB_ELIGIBLE", web_sources=[
        source(f"{DOC}\nĐiều 4.\n1. Hồ sơ\nb) Hồ sơ B.", url="https://news.chinhphu.vn/document"),
    ])
    r["internal_result"]["retrieval_quality"] = "exact_anchor"
    resolution = Orchestrator(legal=Mock())._select_result(r)
    assert resolution["allowed_claim_evidence_ids"] == ["p"]
    assert "web_verification_incomplete" in resolution["warnings"]
    assert not r["web_sources"]


def test_official_domain_with_wrong_clause_does_not_replace_internal_evidence():
    r = record()
    r.update(temporal_mode="none", web_decision="WEB_ELIGIBLE", web_sources=[
        source(f"{DOC}\nĐiều 4.\n2. Hồ sơ\nb) Hồ sơ B."),
    ])
    r["internal_result"]["retrieval_quality"] = "exact_anchor"
    resolution = Orchestrator(legal=Mock())._select_result(r)
    assert resolution["allowed_claim_evidence_ids"] == ["p"]
    assert "web_verification_incomplete" in resolution["warnings"]
    assert not r["web_sources"]


def test_in_force_document_does_not_certify_future_article():
    r = record()
    text = (f"{DOC}\nTình trạng hiệu lực\nCòn hiệu lực"
            "\nĐiều 4.\n1. Hồ sơ\nb) Hồ sơ B."
            "\nĐiều 5. Nghị định này có hiệu lực từ ngày 01/07/2025."
            "\nĐiều 4 của Nghị định này có hiệu lực từ ngày 01/12/2026.")
    w = source(text)
    w["fetched_at"] = "2026-11-30T10:00:00+07:00"
    r.update(temporal_mode="none", web_decision="WEB_ELIGIBLE", web_sources=[w], primary_evidence=[])
    resolution = Orchestrator(legal=Mock())._select_result(r)
    assert resolution["allowed_claim_evidence_ids"] == ["w"]
    assert all(section["reference_only"] for section in resolution["sections"])
    assert "web_verification_incomplete" in resolution["warnings"]
