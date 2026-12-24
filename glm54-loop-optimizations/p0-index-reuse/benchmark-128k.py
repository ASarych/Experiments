
from pathlib import Path
import os, json, urllib.request, time, hashlib, statistics, re
d=Path(os.environ.get('P0_RUN_DIR', r'D:\GLM54-Loop-P0-20261224'))
base=os.environ.get('P0_ENGINE_URL','http://127.0.0.1:18932')
def req(path,payload=None,timeout=1800):
 data=None if payload is None else json.dumps(payload).encode()
 with urllib.request.urlopen(urllib.request.Request(base+path,data,{'Content-Type':'application/json'}),timeout=timeout) as f:
  return json.load(f)
def make(n):
 rows=[f"Archive ledger row {i:05d}: warehouse {i%37:02d}, shift {i%11:02d}, item {i%19:02d}; archived status NORMAL; identifier R{i:05d}." for i in range(n)]
 locs=[int(n*.09),int(n*.48),int(n*.87)]
 keys=['MARBLE-1936','VELVET-7162','ORCHID-4829']
 for i,k in zip(locs,keys):
  rows[i]=f"Archive ledger row {i:05d}: special authorization code is {k}; verified status CONFIRMED."
 query='Return the special authorization codes for archive ledger rows '+', '.join(f'{i:05d}' for i in locs)+ ' in the exact order they were asked, one code per line. Then list the integers from 1 to 50 in ascending order separated by commas. Do not repeat the question.'
 content='Read the archive ledger below exactly.\n'+'\n'.join(rows)+'\n'+query
 p=req('/apply-template',{'messages':[{'role':'user','content':content}],'add_generation_prompt':True,'chat_template_kwargs':{'enable_thinking':False}})['prompt']
 tok=req('/tokenize',{'content':p,'add_special':True})['tokens']
 return p,len(tok),locs,keys
n=3500
for attempt in range(4):
 prompt,nt,locs,keys=make(n)
 print('candidate rows',n,'actual tokens',nt,flush=True)
 if 127700<=nt<=128300: break
 n=max(1,round(n*128000/nt))
else: raise RuntimeError('target token count did not converge')
print('target actual',nt,'needle rows',locs,'codes',keys,flush=True)
(d/'prompt-128k.txt').write_text(prompt,encoding='utf-8')
(d/'prompt-128k-meta.json').write_text(json.dumps({'tokens':nt,'n_rows':n,'locations':locs,'codes':keys,'sha256':hashlib.sha256(prompt.encode()).hexdigest()},indent=2))
runs=[]
def run(mode,np=96):
 (d/'mode.txt').write_text(mode+'\n',encoding='ascii');time.sleep(.5)
 t=time.perf_counter()
 before=(d/'server.err.log').stat().st_size
 print('start',mode,'n_predict',np,flush=True)
 try:
  ans=req('/completion',{'prompt':prompt,'n_predict':np,'temperature':0,'top_k':1,'seed':42,'cache_prompt':False,'return_tokens':True,'n_probs':5,'id_slot':0},timeout=1800)
 except Exception as e:
  runs.append({'mode':mode,'error':str(e),'wall':time.perf_counter()-t})
  (d/'metrics-128k.json').write_text(json.dumps(runs,indent=2));raise
 txt=ans.get('content') or ''
 tokens=ans.get('tokens',[])
 positions=[txt.find(k) for k in keys]
 row={'mode':mode,'startup_draft_cap':15,'requested_n_predict':np,'wall':time.perf_counter()-t,'actual_prompt_tokens':nt,'needle_locations':locs,'content':txt,'tokens':tokens,'tokens_sha256':hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),'timings':ans.get('timings'),'needle_hits':sum(x>=0 for x in positions),'needle_order':positions==sorted(positions) and min(positions)>=0,'probabilities':ans.get('completion_probabilities',[]),'truncated':ans.get('truncated'),'stop_type':ans.get('stop_type'),'log_start':before,'log_end':(d/'server.err.log').stat().st_size}
 runs.append(row)
 (d/'metrics-128k.json').write_text(json.dumps(runs,indent=2))
 print(mode,'wall',row['wall'],'needle',row['needle_hits'],'order',row['needle_order'],'timings',row['timings'],'out',repr(txt[:180]),flush=True)
 if row['timings']['prompt_n']!=nt or row['timings']['predicted_n']<8:
  print('invalid run: wrong actual prompt / early EOS; stop',flush=True); raise RuntimeError('invalid screening')
run('baseline')
run('baseline-eager')
run('reuse')
# Exact recall diagnostic, not performance measurement; fewer output tokens.
run('recall',24)

