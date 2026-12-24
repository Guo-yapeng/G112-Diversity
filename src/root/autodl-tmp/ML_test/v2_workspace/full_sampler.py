"""Fixed v2 full-data budgets. Fresh labels and deterministic per-occurrence augmentation."""
import hashlib
from collections import Counter
from functools import lru_cache
from unittest.mock import patch
import numpy as np

SEED=42
N=2000
CAP=107
ROSTER='59cee06955ccc97e76e13e2be50cb755bd63ed0920b63e05e1eda8d300a1bbbe'

def check(ok,msg):
    if not ok: raise ValueError(msg)

def roster(ds):
    h=hashlib.sha256(('\n'.join(ds.names)+'\n').encode()).hexdigest()
    check(ds.split=='full' and h==ROSTER and len(ds)==len(set(ds.names))==N and ds.names==sorted(ds.info),'Wrong v2 full set')
    groups=[ds.info[n]['scene_group'] for n in ds.names]
    check(len(set(groups))==857 and Counter(groups)['g0895']==160,'Scene mismatch')
    check(all(set(x)<=set(ds.names) for x in ds.templates.values()),'Foreign masks')
    check(sum(int(ds.info[n]['output_boxes']) for n in ds.names)==14498,'Label mismatch')
    return groups

def one(ds,groups,k,covered):
    # As in ViewOrder, keep all rare repeats at the same effective batch budget.
    rng=np.random.default_rng([SEED,k,113])
    ids=ds.epoch_indices(SEED+k,balance=True)
    cnt=Counter(ids)
    check(len(cnt)==N and len(ids)>=N and max(cnt.values())<=2,'Bad rare sampler')
    singles=[i for i in ids if cnt[i]==1]
    drop=set(rng.choice(singles,len(ids)-N,replace=False))
    ids=[i for i in ids if i not in drop]
    rng.shuffle(ids)
    seen=Counter()
    keys=[]
    for i in ids:
        keys.append((i,k,seen[i]))
        seen[i]+=1
    before=Counter(groups[i] for i in ids)
    changed=0
    if k>72:
        rng=np.random.default_rng([SEED,k,108])
        freq=before.copy()
        move=[]
        for g,count in freq.items():
            if count>CAP:
                move.extend(rng.choice([j for j,i in enumerate(ids) if groups[i]==g],count-CAP,replace=False))
        changed=len(move)
        used={groups[i] for i,q in seen.items() if q>1}
        for occ in (0,1):
            for idx in rng.permutation(N):
                if not move: break
                i=int(idx)
                g=groups[i]
                if freq[g]>=CAP or seen[i]!=occ or (occ and g in used): continue
                keys[move.pop()]=(i,k,occ)
                freq[g]+=1
                if occ: used.add(g)
        check(not move,'Cap redistribution failed')
    counts=Counter(i for i,_,_ in keys)
    fixed=0
    if k in (20,80):
        # In the last epoch prefer a missing image over an already covered one in the same scene.
        for i in sorted(set(range(N))-covered-set(counts)):
            j=next((j for j,(m,_,_) in enumerate(keys) if m in covered and counts[m]==1 and groups[m]==groups[i]),None)
            check(j is not None,'Cannot complete roster')
            counts[keys[j][0]]-=1
            keys[j]=(i,k,0)
            counts[i]+=1
            fixed+=1
    actual=Counter(i for i,_,_ in keys)
    freq=Counter(groups[i] for i,_,_ in keys)
    check(len(keys)==N==len(set(keys)) and max(actual.values())<=2,'Invalid view order')
    if k>72: check(max(freq.values())<=CAP,'Cap breached')
    covered.update(actual)
    return keys,dict(samples=N,unique=len(actual),repeated=N-len(actual),offset_epoch=k,
        target_before=before['g0895'],target=freq['g0895'],reassigned=changed,coverage_swaps=fixed,
        groups=len(freq),covered=len(covered),order_sha256=hashlib.sha256(np.asarray(keys,dtype='<i8').tobytes()).hexdigest())

def orders(ds):
    from train_prep import dataset
    groups=roster(ds)
    result={}
    # This memo is local to sampler construction, never saved or used to load training targets.
    with patch.object(dataset,'_boxes',lru_cache(maxsize=N)(dataset._boxes)):
        for arm,offset,end in [('F01',0,72),('F02',72,8)]:
            covered=set()
            result[arm]={}
            for ep in range(1,end+1):
                result[arm][ep]=one(ds,groups,offset+ep,covered)
                if ep==(20 if arm=='F01' else 8): check(len(covered)==N,'Incomplete training coverage')
    return result

class FullOrder:
    def __init__(self,ds,plan):
        self.ds,self.plan=ds,plan
        self.keys=[]
    def reset(self,epoch,probe=False):
        check(not probe,'No probe in formal training')
        self.keys,stats=self.plan[epoch]
        return stats
    def __iter__(self): return iter(self.keys)
    def __len__(self): return len(self.keys)
