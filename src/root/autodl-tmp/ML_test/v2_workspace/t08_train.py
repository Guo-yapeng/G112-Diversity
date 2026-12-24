"""Independent T08 replay of T03, modifying only the sampled indices."""
from collections import Counter
import hashlib
from unittest.mock import patch
import numpy as np
import t34_train as base
from t34_views import _paired
from t12_views import ROOT, SOURCE, check_scores
from v2_run import dump, event, identity, now, read
from v2_entry import prepared, require, sha, HERE

OLD=ROOT/'t34_s03_v2_f0_1217_a'
CAP=107
TARGET='g0895'


class CappedOrder(base.NewOrder):
    def reset(self,epoch,probe=False):
        require(not probe,'Probe not a training epoch')
        self.control=super().reset(epoch)
        self.original=list(self.keys)
        groups=[self.ds.info[n]['scene_group'] for n in self.ds.names]
        ep=epoch+72
        rng=np.random.default_rng([self.seed,ep,108])
        seen=Counter(i for i,e,m in self.keys)
        use=Counter(groups[i] for i,e,m in self.keys)
        move=[]
        for g,k in use.items():
            if k>CAP:
                move.extend(rng.choice([j for j,(i,e,m) in enumerate(self.keys) if groups[i]==g],k-CAP,replace=False))
        self.changed=len(move)
        used={groups[i] for i,v in seen.items() if v>1}
        for occ in (0,1):
            for idx in rng.permutation(len(groups)):
                if not move:
                    break
                i=int(idx)
                g=groups[i]
                if use[g]>=CAP or seen[i]!=occ or (occ and g in used):
                    continue
                self.keys[move.pop()]=(i,ep,occ)
                use[g]+=1
                if occ:
                    used.add(g)
        n=len(self.keys)
        unique=len({k[0] for k in self.keys})
        self.freq=Counter(groups[k[0]] for k in self.keys)
        require(n==1344 and len(set(self.keys))==n and max(self.freq.values())<=CAP and not move,
                'Invalid budget, duplicate view or scene cap violation')
        require(all(k[1]==ep and k[2] in (0,1) for k in self.keys),'Augmentation seed')
        return dict(samples=n,unique=unique,repeated=n-unique,
                    order_sha256=hashlib.sha256(np.asarray(self.keys,dtype='<i8').tobytes()).hexdigest())


def audit(ds,keys):
    cnt=np.zeros((2,12),dtype=np.int64)
    h=hashlib.sha256()
    target_views=0
    for i,e,m in keys:
        sample=ds.items[i]
        target=int(ds.info[ds.names[i]]['scene_group']==TARGET)
        target_views+=target
        crop,*_=_paired(sample['labels'],sample['depth_format'],i,e,m,42,(864,1536))
        rect,y=crop[0]
        cnt[target]+=np.bincount(y[:,0].astype(int),minlength=12)
        h.update(np.asarray([i,e,m,*rect,len(y)],dtype='<i8').tobytes())
        h.update(y.astype('<f8',copy=False).tobytes())
    return dict(boxes=int(cnt.sum()),boxes_by_class=cnt.sum(0).tolist(),target_boxes=cnt[1].tolist(),
                target_views=target_views,geometry_sha256=h.hexdigest())


def run_arm(root,store,ref,orig,codes,resuming):
    old=read(OLD/'plan.json')
    cfg=base.config('T08',orig,codes,ref)
    other=old['configs']['T03']
    require({k for k in cfg if cfg[k]!=other[k]}=={'exp','code'} and set(cfg)==set(other),'Different conditions')
    cfg.update(phase='t08_scene_cap',sampling_cap=dict(max_per_group=CAP,stream=108,prefer_unsampled=True))
    event(root,'preflight')
    init=base.preflight(root,orig,store,ref)
    require(init==old['preflight'] and store.digest==old['ram'],'Different S03 initialization')
    base.release()
    raw=prepared(0,'train')
    ds=store.apply(raw)
    order=CappedOrder(raw,42,True)
    pairs={}
    coverage=set()
    for ep in range(1,9):
        info=order.reset(ep)
        control=old['paired'][str(ep)]
        a=audit(ds,order.original)
        b=audit(ds,order.keys)
        require(order.control==control['order'] and all(a[k]==control['stats']['T03'][k] for k in
                  ('boxes','boxes_by_class','geometry_sha256')),'Cannot reproduce T03')
        require(b['target_views']==CAP and order.changed==a['target_views']-CAP,'Unexpected redistribution')
        pairs[str(ep)]=dict(order=info,original=order.control,changed=order.changed,stats=dict(T03=a,T08=b))
        coverage.update(k[0] for k in order.keys)
    require(len(coverage)==1332 and sum(x['changed'] for x in pairs.values())==396 and
            sum(x['stats']['T08']['boxes'] for x in pairs.values())==75625,'Local sampling simulation mismatch')
    plan=dict(job=root.name,config=cfg,preflight=init,paired=pairs,ram=store.digest,
              roster_sha256=sha(SOURCE/'roster.json'),source=ref['checkpoint'],seed=42,
              control_sha256=sha(OLD/'plan.json'),control_recheck=sha(OLD/'T03/recheck.json'),coverage=len(coverage))
    if resuming:
        require(read(root/'plan.json')==plan,'Changed T08 plan')
    else:
        dump(root/'plan.json',plan)
        dump(root/'roster.json',read(SOURCE/'roster.json'))
        dump(root/'layout.json',read(OLD/'layout.json'))
    event(root,'paired_verified',changed=396,cap=CAP,coverage=len(coverage))
    run=root/'T08'
    require(all(sha(HERE/n)==h for n,h in codes.items()),'Trainer changed')
    if not (run/'complete.json').is_file():
        event(root,'training',arm='T08')
        # Keep the signed T03 implementation intact. Only its sampler factory is replaced.
        with patch.object(base,'NewOrder',CappedOrder):
            base.fit(run,cfg,orig,store,ref,plan,resuming)
        base.release()
    done=read(run/'complete.json')
    require(done['steps']==672 and done['epochs']==8 and done['signature']==identity(cfg)
            and read(run/'config.json')==cfg,'Incomplete T08')
    epochs=[]
    for ep in range(1,9):
        rec=read(run/f'epoch_{ep:03d}.json')
        prior=read(OLD/f'T03/epoch_{ep:03d}.json')
        require(all(rec[k]==prior[k] for k in ('step','lr','lr_by_group','samples','backbone_frozen')) and
                rec['sampling']==pairs[str(ep)]['order'] and rec['boxes']==pairs[str(ep)]['stats']['T08']['boxes'],
                'Epoch audit failed')
        epochs.append(rec)
    checks={tag:read(run/(tag+'.json')) for tag in ('best','last')}
    for tag,h in checks.items():
        require(sha(run/(tag+'.pt'))==h['sha256'] and h['epoch']==(done['best_epoch'] if tag=='best' else 8),
                'Bad T08 snapshot')
    if not (run/'recheck.json').exists() or read(run/'status.json')['event']!='verified':
        event(root,'rechecking')
        base.recheck(run,cfg,store,ref)
        base.release()
    report=read(run/'recheck.json')
    check_scores(report['validation'],ref['scores'])
    require(report['checkpoint']==checks['best'] and sha(run/report['snapshot']['file'])==report['snapshot']['sha256'],
            'Bad T08 replay')
    require(all(sha(HERE/n)==h for n,h in codes.items()) and base.core.code_hashes()==orig['code'],'Changed sources')
    return dict(job=root.name,finished=now(),plan_sha256=sha(root/'plan.json'),code=codes,complete=done,
                checkpoints=checks,epochs=epochs,recheck=report,recheck_sha256=sha(run/'recheck.json'))
