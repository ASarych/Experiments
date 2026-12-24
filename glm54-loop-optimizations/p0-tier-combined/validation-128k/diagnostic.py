from pathlib import Path
import json,urllib.request,time,hashlib
p=Path(__file__).parent;root=p.parent;base='http://127.0.0.1:18932'
def req(path,payload=None,timeout=150):
 data=None if payload is None else json.dumps(payload).encode()
 with urllib.request.urlopen(urllib.request.Request(base+path,data,{'Content-Type':'application/json'}),timeout=timeout) as f:return json.load(f)
a=json.loads((p/'combined-baseline.json').read_text());b=json.loads((p/'combined-reuse.json').read_text()); print('matched token SHA parity',a['tokens_sha256']==b['tokens_sha256'],a['tokens_sha256'],b['tokens_sha256'],flush=True)
prompt=(root/'prompt.txt').read_text(encoding='utf-8');nt=len(req('/tokenize',{'content':prompt,'add_special':True})['tokens']); assert 10000<nt<25000,nt
log=p/'combined-err.log';start=log.stat().st_size;(p/'p0-trace.txt').write_text('1\n');time.sleep(.2)
try:
 print('short diagnostic ONLY',nt,flush=True);res=req('/completion',{'prompt':prompt,'n_predict':64,'temperature':0,'top_k':1,'seed':42,'cache_prompt':False,'return_tokens':True,'id_slot':0}); print('diagnostic done',res.get('timings'),flush=True)
finally:(p/'p0-trace.txt').write_text('0\n')
lines=log.read_bytes()[start:].decode(errors='replace').splitlines();receipt=[l for l in lines if '[HTRC loop' in l or 'graphs reused' in l or 'draft acceptance' in l]; (p/'diagnostic-short.json').write_text(json.dumps({'prompt_tokens':nt,'trace':True,'diagnostic_not_performance':True,'receipts':receipt,'content':res.get('content'),'timings':res.get('timings')},indent=2));print('\n'.join(receipt[-20:]))
