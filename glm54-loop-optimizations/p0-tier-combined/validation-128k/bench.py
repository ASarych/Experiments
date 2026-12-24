from pathlib import Path
import json, urllib.request, time, hashlib, subprocess, sys, re
p=Path(__file__).parent; root=p.parent; arm=sys.argv[1]; mode=sys.argv[2] if len(sys.argv)>2 else 'pinned'; base='http://127.0.0.1:18932'
def req(path,payload=None,timeout=1800,server=base):
 data=None if payload is None else json.dumps(payload).encode()
 with urllib.request.urlopen(urllib.request.Request(server+path,data,{'Content-Type':'application/json'}),timeout=timeout) as f:return json.load(f)
def gpu():
 return subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu','--format=csv,noheader,nounits']).decode().strip()
if mode=='smoke':
 a=req('/v1/chat/completions',{'model':'bonsai-25-27b-256k','messages':[{'role':'user','content':'What is 2+3? Answer just the number.'}],'max_tokens':32,'temperature':0,'stream':False},120,'http://127.0.0.1:18931')
 (p/f'{arm}-smoke.json').write_text(json.dumps(a,indent=2)); print('SMOKE',arm,a.get('choices'),flush=True);sys.exit(0)
if arm=='combined':
 (p/'p0-mode.txt').write_text(mode+'\n',encoding='ascii');time.sleep(.4)
prompt=(root/'prompt-128k.txt').read_text(encoding='utf-8');meta=json.loads((root/'prompt-128k-meta.json').read_text()); assert hashlib.sha256(prompt.encode()).hexdigest()==meta['sha256']; nt=len(req('/tokenize',{'content':prompt,'add_special':True})['tokens']);assert nt==meta['tokens']
keys=meta['codes'];log=p/f'{arm}-err.log';before=log.stat().st_size;t=time.perf_counter();m0=gpu();print('START',arm,mode,nt,m0,flush=True)
try:
 ans=req('/completion',{'prompt':prompt,'n_predict':96,'temperature':0,'top_k':1,'seed':42,'cache_prompt':False,'return_tokens':True,'n_probs':5,'id_slot':0})
except Exception as e:
 (p/f'{arm}-{mode}.json').write_text(json.dumps({'arm':arm,'mode':mode,'error':str(e),'wall':time.perf_counter()-t,'log_start':before,'log_end':log.stat().st_size},indent=2));raise
wall=time.perf_counter()-t;txt=ans.get('content') or '';tokens=ans.get('tokens',[]);pos=[txt.find(k) for k in keys];row={'arm':arm,'mode':mode,'startup_draft_cap':7,'requested_n_predict':96,'wall':wall,'actual_prompt_tokens':nt,'content':txt,'tokens':tokens,'tokens_sha256':hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),'timings':ans.get('timings'),'needle_hits':sum(x>=0 for x in pos),'needle_order':pos==sorted(pos) and min(pos)>=0,'probabilities':ans.get('completion_probabilities',[]),'truncated':ans.get('truncated'),'stop_type':ans.get('stop_type'),'log_start':before,'log_end':log.stat().st_size,'gpu_before':m0,'gpu_after':gpu(),'harness_bypassed':True,'cache_prompt':False}
(p/f'{arm}-{mode}.json').write_text(json.dumps(row,indent=2));print('RESULT',arm,mode,'wall',wall,'needle',row['needle_hits'],'timings',row['timings'],'out',repr(txt[:220]),flush=True)
if row['timings']['prompt_n']!=nt or row['timings']['predicted_n']<8:raise RuntimeError('wrong actual prompt or early EOS')
