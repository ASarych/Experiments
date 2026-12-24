
"""Counterexample for the actual HTRC histogram cutoff/atomic append semantics.

This proves non-determinism is *possible* when a cutoff bucket is oversubscribed.
It is not proof that the 128K run actually hit such a bucket.
"""
from itertools import permutations
from collections import Counter
def actual_policy(bins, budget, scheduler_order):
    hist=Counter(bins)
    cumulative=0
    cut=0
    for b in sorted(hist,reverse=True):
        cumulative += hist[b]
        if cumulative >= budget:
            cut=b;break
    out=[]
    for p in scheduler_order:
        if bins[p]>cut and len(out)<budget:
            out.append(p)
    for p in scheduler_order:
        if bins[p]==cut and len(out)<budget:
            out.append(p)
    return cut,tuple(out)
def stable_policy(bins,budget):
    # Same bucket rank as current implementation; tie = smallest physical
    # page IDs, final selected order ascending for K/V locality.
    ranked=sorted(range(len(bins)),key=lambda p:(-bins[p],p))[:budget]
    return tuple(sorted(ranked))
bins=[19,17,17,17,16]
budget=2
possible={tuple(sorted(actual_policy(bins,budget,o)[1])) for o in permutations(range(len(bins)))}
assert possible=={(0,1),(0,2),(0,3)}
assert stable_policy(bins,budget)==(0,1)
# Equal logits among cutoff pages can coexist with arbitrary V values;
# simple uniform-logit example demonstrates different attention outcomes.
values=[0.0,1.0,100.0,-20.0,0.0]
outputs={p:sum(values[i] for i in p)/len(p) for p in possible}
assert len(set(outputs.values()))==3
print('cutoff bucket:',actual_policy(bins,budget,range(len(bins)))[0])
print('same scores, possible selected sets:',sorted(possible))
print('example equal-logit attention outputs:',outputs)
print('stable tie policy (lowest page IDs, ordered):',stable_policy(bins,budget))
print('PASS: source atomic-append policy admits multiple selected sets under cutoff tie')

