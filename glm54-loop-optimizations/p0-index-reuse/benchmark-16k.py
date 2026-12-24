
from pathlib import Path
import os, json, urllib.request, urllib.error, time, hashlib, sys
d=Path(os.environ.get('P0_RUN_DIR', r'D:\GLM54-Loop-P0-20261224'))
base=os.environ.get('P0_ENGINE_URL','http://127.0.0.1:18932')
def request(path,payload=None,timeout=600):
 data=None if payload is None else json.dumps(payload).encode()
 req=urllib.request.Request(base+path,data,{'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=timeout) as f: return json.load(f)
deadline=time.time()+180
while time.time()<deadline:
 try:
  if request('/health',timeout=2).get('status')=='ok': break
 except Exception: pass
 time.sleep(.5)
else: raise RuntimeError('health timeout')
# Mixed synthetic records; deliberately distinct needle at a mid-context location.
lines=[f"Ledger row {i:04d}: warehouse {i%37:02d}, shift {i%11:02d}, item {i%19:02d}; archived status NORMAL; identifier R{i:04d}." for i in range(460)]
lines[211]="Ledger row 0211: special authorization code is VELVET-7162; warehouse 08; archived status CONFIRMED."
prompt='Read the archival ledger below exactly. You will be asked for one authorization code and then a short deterministic listing.\n'+'\n'.join(lines)+'\nQuestion: What is the special authorization code in row 0211? Give the code on the first line, then write the integers from 1 to 25 in ascending order separated by commas.\nAnswer:'
prompt=request('/apply-template',{'messages':[{'role':'user','content':prompt}],'add_generation_prompt':True,'chat_template_kwargs':{'enable_thinking':False}})['prompt']
print('template end',repr(prompt[-200:]),flush=True)
tn=request('/tokenize',{'content':prompt,'add_special':True})['tokens']
print('prompt tokens',len(tn),flush=True)
(d/'prompt.txt').write_text(prompt,encoding='utf-8')
runs=[]
def run(mode,nmax,n_predict=64):
 (d/'mode.txt').write_text(mode+'\n',encoding='ascii');time.sleep(.4)
 t=time.perf_counter()
 before=(d/'server.err.log').stat().st_size
 try:
  result=request('/completion',{'prompt':prompt,'n_predict':n_predict,'temperature':0,'top_k':1,'seed':42,'cache_prompt':False,'speculative.n_max':nmax,'return_tokens':True,'n_probs':5,'id_slot':0},timeout=900)
 except Exception as e:
  runs.append({'mode':mode,'nmax':nmax,'error':str(e)})
  (d/'metrics-v2.json').write_text(json.dumps(runs,indent=2));raise
 elapsed=time.perf_counter()-t
 tokens=result.get('tokens',[])
 row={'mode':mode,'nmax':nmax,'wall':elapsed,'prompt_tokens':len(tn),'content':result.get('content'),'tokens':tokens,'tokens_sha256':hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),'timings':result.get('timings'), 'correct_needle':'VELVET-7162' in result.get('content',''),'response_keys':list(result),'log_start':before,'log_end':(d/'server.err.log').stat().st_size}
 if 'completion_probabilities' in result: row['probabilities']=result['completion_probabilities']
 runs.append(row)
 (d/'metrics-v2.json').write_text(json.dumps(runs,indent=2))
 print(mode,nmax,'elapsed',round(elapsed,2),'correct',row['correct_needle'],'timings',row['timings'],'output',repr(row['content'])[:120],flush=True)
 return row
run('baseline',7,64)
run('baseline-eager',7,64)
run('reuse',7,64)
# Stop rather than spending GPU on invalid screening.
log=(d/'server.err.log').read_text(errors='replace')
import re
hits=[int(x) for x in re.findall(r'\[HTRC loop pair\].*?used=(\d+)',log)]
if not hits or max(hits)==0:
 print('No observed pair hit; stopping after screening',flush=True)
 sys.exit(3)
run('recall',7,24)
run('adaptive',7,24)
run('baseline-eager',0,32)
run('reuse',0,32)
run('baseline-eager',15,48)
run('reuse',15,48)

