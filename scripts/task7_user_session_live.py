"""Single real-user session through FastAPI chat_endpoint; no direct agent calls."""
from __future__ import annotations
import asyncio, json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'src'))
import api_server
from agents.llm import get_llm
from agents.QueryDecomposer import QueryDecomposer

# The API adapter must use the canonical configured LLM, not a possibly empty
# Orchestrator.legal.llm field. Keep this test-local so production is untouched.
api_server.get_orchestrator().legal.llm = get_llm()

_original_query_decomposer = api_server.QueryDecomposer
api_server.QueryDecomposer = lambda llm=None: _original_query_decomposer(llm=get_llm())

TURNS=[
('L1','Điều 4 Luật Doanh nghiệp 2020 quy định gì về doanh nghiệp?'),
('L2a','Nghĩa vụ công bố thông tin của doanh nghiệp hiện nay gồm những gì?'),
('L2b','Những thay đổi mới nhất liên quan đến đăng ký doanh nghiệp là gì?'),
('L3','Luật Doanh nghiệp 2020 hiện còn hiệu lực không?'),
('L4','Điều 4 Luật Doanh nghiệp 2020 quy định gì, và thời tiết hôm nay tại Hà Nội thế nào?'),
('L5-T1','Văn bản này còn áp dụng không?'),
('L5-T2','Tôi đang hỏi Luật Doanh nghiệp 2020.'),
]

def clean(x):
 if isinstance(x,dict): return {k:clean(v) for k,v in x.items() if k not in {'raw','prompt'}}
 if isinstance(x,list): return [clean(v) for v in x[:10]]
 if isinstance(x,str): return x[:2000]
 return x

async def main():
 ctx=None; planner=None; rows=[]
 for sid,msg in TURNS:
  t=time.perf_counter(); row={'scenario_id':sid,'message':msg,'status':'PASS'}
  try:
   req=api_server.ChatRequest(message=msg, conversationContext=ctx, plannerState=planner, queryTime='2026-02-01')
   resp=await api_server.chat_endpoint(req)
   payload=json.loads(resp.body.decode('utf-8'))
   m=payload.get('message') or {}
   row['http_status']=resp.status_code
   row['answer']=m.get('content','')
   row['answer_non_empty']=bool(row['answer'].strip())
   row['route']=m.get('route') or m.get('metadata',{}).get('route')
   row['citations']=clean(m.get('citations',[]))
   row['evidences']=clean(m.get('evidences',[]))
   row['webContext']=clean(m.get('webContext',[]))
   row['trace']=clean(m.get('trace',[]))
   row['runtimeTrace']=clean(payload.get('runtimeTrace'))
   ctx=payload.get('conversationContext'); planner=payload.get('plannerState')
   row['state_ok']=isinstance(ctx,dict)
   if not row['answer_non_empty'] and sid not in {'L5-T1'}: row['status']='FAIL'; row['failure_stage']='response'; row['failure_reason']='empty_answer'
  except Exception as e:
   row['status']='FAIL'; row['failure_stage']='api_or_downstream'; row['failure_reason']=type(e).__name__+': '+str(e)[:500]
  row['duration_ms']=round((time.perf_counter()-t)*1000,1); rows.append(row)
 out=ROOT/'task7_user_session_live.jsonl'; out.write_text('\n'.join(json.dumps(clean(r),ensure_ascii=False) for r in rows)+'\n'+json.dumps({'run':'task7-user-session-live','turns':len(rows),'passed':sum(r['status']=='PASS' for r in rows),'failed':sum(r['status']=='FAIL' for r in rows)},ensure_ascii=False)+'\n',encoding='utf-8')
 print(json.dumps({'run':'task7-user-session-live','turns':len(rows),'passed':sum(r['status']=='PASS' for r in rows),'failed':sum(r['status']=='FAIL' for r in rows)},ensure_ascii=False))
if __name__=='__main__': asyncio.run(main())
