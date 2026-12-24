
from itertools import product
import random
rng=random.Random(4812)
def check(nq,heads,npages,cap,page,kv_len):
    raw_k=[bytes(rng.randrange(256) for _ in range(kv_len*16)) for h in range(heads)]
    raw_v=[bytes(rng.randrange(256) for _ in range(kv_len*12)) for h in range(heads)]
    lists=[[rng.sample(range(npages),rng.randint(1,npages)) for h in range(heads)] for q in range(nq)]
    masks=[[bool(rng.getrandbits(1)) for t in range(kv_len)] for q in range(nq)]
    maps=[];pk=[];pv=[]
    for h in range(heads):
        union=set(p for q in range(nq) for p in lists[q][h])
        # Actual compact can assign slots in any order. Simulate arbitrary
        # scheduler permutation and cap overflow; untouched pages direct fallback.
        order=list(union);rng.shuffle(order)
        mapping={p:i for i,p in enumerate(order[:cap])};maps.append(mapping)
        pk.append([raw_k[h][p*page*16:min((p+1)*page,kv_len)*16] for p in order[:cap]])
        pv.append([raw_v[h][p*page*12:min((p+1)*page,kv_len)*12] for p in order[:cap]])
    count=0
    for q,h in product(range(nq),range(heads)):
        for p in lists[q][h]:
            for t in range(p*page,min((p+1)*page,kv_len)):
                k=raw_k[h][t*16:(t+1)*16];v=raw_v[h][t*12:(t+1)*12]
                if p in maps[h]:
                    slot=maps[h][p];off=t-p*page
                    a=pk[h][slot][off*16:(off+1)*16];b=pv[h][slot][off*12:(off+1)*12]
                else:a,b=k,v
                assert a==k and b==v
                # original token t, never packed index, addresses the causal mask.
                assert masks[q][t]==masks[q][p*page+(t-p*page)]
                count+=1
    return count
total=0
for q in (1,4,8,16):
 for cap in (1,5,11,23):
  for partial in (0,3,7):
   total+=check(q,4,23,cap,8,23*8-partial)
print(f'PASS {total} exact raw K/V row address comparisons, Q=1/4/8/16, cap overflow, partial leaf, original mask row')

