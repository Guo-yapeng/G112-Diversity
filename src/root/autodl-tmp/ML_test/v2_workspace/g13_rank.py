"""G13 CPU experiment. Learn score corrections for real H12 fused predictions."""
from collections import Counter
from pathlib import Path
import os
import numpy as np
import torch
import g10_roi as ref
import g06_transfer as tr
import g04_fit as fit
import g04_tables as tab
import g04_run as fusion
import g02_cpu as lr
import v2_metrics as met
import v2_entry as v
import dual_validate as dv
from v2_entry import require,sha
from v2_run import read,dump,event,now,space,identity
from t12_eval import load_predictions

RUN=ref.ROOT/'g13_rank_v2_1218_a'
FILES=ref.FILES+['g06_transfer.py','g13_rank.py','g04_tables.py','g04_fit.py','g04_run.py','g02_cpu.py']
KEEP=ref.KEEP
PENALTY=.008
CAP=1.25
ARMS={'pre':('pre',1.),'final':('final',1.),'light':('final',.5)}


def archives(k):
    ds=v.prepared(k,'val')
    trn=v.prepared(k,'train')
    scenes=np.asarray([ds.info[n]['scene_group'] for n in ds.names])
    require(not set(scenes)&{trn.info[n]['scene_group'] for n in trn.names},'Detector scene leak')
    groups=lr.grouped_split(scenes.tolist())
    if k==0:
        path=tr.Z/'inputs'
        dest=tr.Z/'protected'
        where=tr.Z/'crossfit/e12'
        require([x['name'] for x in read(path/'split.json')]==ds.names and
                sha(dest/'summary.json')==read(dest/'status.json')['sha256'],'G04 source')
        it=read(dest/'summary.json')['epochs']['12']
        digest=read(where/'summary.json')['models_sha256']
    else:
        s=read(tr.B/'quality/summary.json')
        require(s['complete'] and read(tr.B/'summary.json')['scores']==sha(tr.B/'quality/summary.json')
                and read(tr.B/'roster.json')['val']==ds.names,'G05 source')
        path=dest=tr.B/'quality'/s['attempt']
        where=path/'e12'
        it=s['results']['H12']
        digest=s['models']['12']['model_sha256']
    require(sha(path/'features.npz')==tr.PIN[k] and sha(where/'models.json')==digest,'Changed inputs')
    with np.load(path/'features.npz',allow_pickle=False) as f:
        arr={n:f[n] for n in f.files}
    require(arr['count'].shape==(len(ds),3) and (arr['count'][:,0]==100).all(),'Wrong frame count')
    models=read(where/'models.json')
    require(len(models)==5 and set(groups)==set(range(5)),'Missing internal folds')
    for i,m in enumerate(models):
        held=set(scenes[groups==i])
        require(m['fold']==i and held==set(m['held']) and set(m['fit'])==set(scenes)-held,
                'Internal calibration training leak')
    inner=load_predictions(dest,it)
    key=f'H12_from{2-k}_to{k}'
    target=read(ref.G06/'summary.json')['transfer'][key]
    weights=ref.G06/(key+'_model.json')
    require(target['fit']==2-k and target['target']==k and target['epoch']==12 and
            sha(weights)==target['model_sha256'],'Calibration direction')
    outer=load_predictions(ref.G06,target)
    require([x['name'] for x in inner]==ds.names==[x['name'] for x in outer] and
            all(len(x['pred'])==100 for x in inner+outer),'Missing predictions')
    sources=dict(inner=it['snapshot'],outer=target['snapshot'],inner_models=digest,
                 outer_model=target['model_sha256'],scenes=identity(sorted(set(scenes))))
    return dict(ds=ds,scenes=scenes,groups=groups,models=models,outer_model=read(weights),
                inner=inner,outer=outer,arr=arr,sources=sources,baseline=target['scores'])


def aligned(row,z,model):
    """Use the stored model to map H12's score-sorted rows back to G01 indices."""
    a=z['a']
    ix=z['ix']
    q=z['b'][z['iy']]
    u=model['mix']
    common=fit.transform(z['common'],u['x'])@u['coeff']+u['bias']
    edge=lr.sigmoid(common[:,None]+fit.transform(z['side'],u['side'])@u['edge_coeff'])
    score=lr.sigmoid(lr.logit(a[:,5])+lr.apply(model['rank'],z['za']))
    replay=a.copy()
    replay[ix,1:5]=fusion.coords(a[ix],q,edge)
    use=~np.isin(a[:,0],KEEP)
    replay[use,5]=score[use]
    p=np.asarray(row['pred'],float)
    order=np.argsort(-replay[:,5],kind='stable')
    # Handle a last-bit difference between batch and single-frame BLAS for tied scores.
    if not np.allclose(replay[order],p,atol=1.e-9,rtol=0):
        diff=np.abs(p[:,None]-replay[None]).max(2)
        for i in range(len(p)):
            j=diff[i].argmin()
            order[i]=j
            diff[:,j]=np.inf
    require(np.allclose(replay[order],p,atol=1.e-9,rtol=0) and len(set(order))==100,'H12 replay mismatch')
    return order,p


def features(p,order,z,views,other):
    """No labels. Disagreement, movement, view consistency and competition after fusion."""
    a=z['a'][order]
    shape=p[:,[3,4,3,4]]
    corners=lr.corners(p)
    moved=np.abs(corners-lr.corners(a))/shape
    peer=z['a'].copy()
    peer[z['ix']]=z['b'][z['iy']]
    peer=peer[order]
    diff=np.abs(lr.corners(peer)-lr.corners(a))/shape
    gap=np.abs(lr.corners(peer)-corners)/shape
    own=lr.iou(p,p)
    np.fill_diagonal(own,0)
    same=p[:,0,None]==p[None,:,0]
    stronger=np.arange(len(p))[None,:]<np.arange(len(p))[:,None]
    rival=own*same*stronger
    s=p[:,5]
    x=[s,lr.logit(s),a[:,5],lr.logit(a[:,5])-lr.logit(s),
       np.log((p[:,3:5]*[1536,864]).clip(.1)),np.log(p[:,3]/p[:,4]),
       (np.minimum(corners,1-corners)/shape<.04).sum(1),
       moved.mean(1),moved.max(1),gap.mean(1),gap.max(1),diff.max(1),
       moved.mean(1)*s,gap.mean(1)*s,np.diag(lr.iou(p,a)),
       (rival*s[None]).max(1),rival.max(1),(rival>.5).sum(1),
       s*(rival>.5).any(1),(own*~same*s[None]).max(1)]
    for q in (z['b'],other):
        agreement=lr.iou(p,q)*(p[:,0,None]==q[None,:,0])
        peak=agreement.max(1,initial=0)
        support=(agreement*q[None,:,5]).max(1,initial=0)
        x.extend([peak,support,s*peak,s*support])
    for b in (views[order,:4],views[order,4:]):
        lo=b[:,:,2:4]-b[:,:,4:6]/2
        hi=b[:,:,2:4]+b[:,:,4:6]/2
        error=np.abs(np.concatenate([lo,hi],2)-corners[:,None,:])/shape[:,None,:]
        w=b[:,:,1]*(b[:,:,0]>.35)
        d=(w*error.mean(2)).sum(1)/w.sum(1).clip(.001)
        x.extend([d,d*s,w.mean(1),w.std(1)])
    return np.column_stack(x)


def matrix(side,inner):
    arr=side['arr']
    offset=0
    xx,pre,post=[],[],[]
    rows=side['inner' if inner else 'outer']
    for i,(counts,row) in enumerate(zip(arr['count'],rows,strict=True)):
        block=[]
        for n in counts:
            block.append({k:a[offset:offset+n] for k,a in arr.items() if k!='count'})
            offset+=n
        z=tab.describe(block,12)
        model=side['models'][side['groups'][i]] if inner else side['outer_model']
        order,p=aligned(row,z,model['model'])
        xx.append(features(p,order,z,block[0]['views'],block[2]['pred']))
        before=z['a'][order].copy()
        before[:,5]=p[:,5]
        pre.append(before)
        post.append(p)
    x=np.concatenate(xx)
    require(len(x)==100*len(rows) and np.isfinite(x).all() and offset==len(arr['pred']),'Feature integrity')
    return x,np.stack(pre),np.stack(post)


def quality(rows,truth):
    y=np.zeros((len(rows),10),bool)
    for c in np.unique(rows[:,0]):
        ix=rows[:,0]==c
        y[ix]=met._match(rows[ix],truth[truth[:,0]==c])
    return y


def train(side):
    # Only same-side G04/G05 scene-held-out scores. G06 reverse transfer is excluded.
    x,before,after=matrix(side,True)
    counts=Counter(side['scenes'])
    y={'pre':[],'final':[]}
    total=0
    for n,a,p in zip(side['ds'].names,before,after,strict=True):
        gt=np.loadtxt(v.V2/'labels'/Path(n).with_suffix('.txt'),ndmin=2,encoding='utf-8-sig').reshape(-1,5)
        total+=len(gt)
        y['pre'].append(quality(a,gt))
        y['final'].append(quality(p,gt))
    require(total=={667:4588,666:4569}[len(before)],'Unexpected training labels')
    keep=~np.isin(after[:,:,0].ravel(),KEEP)
    s=after[:,:,5].ravel()[keep]
    weights=np.repeat([1/np.sqrt(counts[g]) for g in side['scenes']],100)[keep]*(.1+np.sqrt(s))
    hits={k:np.concatenate(vals)[keep] for k,vals in y.items()}
    models={k:lr.fit(x[keep],a.mean(1),weights,PENALTY,offset=lr.logit(s)) for k,a in hits.items()}
    changed=hits['pre']!=hits['final']
    stats=dict(frames=len(before),scenes=len(counts),gt=total,samples=len(s),dimensions=x.shape[1],
               changed=int(changed.any(1).sum()),changed_per_iou=changed.sum(0).tolist(),
               positive=int(hits['final'].any(1).sum()))
    return models,stats


def render(side,models):
    x,_,p=matrix(side,False)
    s=p[:,:,5]
    keep=np.isin(p[:,:,0],KEEP)
    shifts={k:lr.apply(m,x).reshape(s.shape).clip(-CAP,CAP) for k,m in models.items()}
    for tag,(which,scale) in ARMS.items():
        prob=lr.sigmoid(lr.logit(s)+scale*shifts[which])
        require(np.isfinite(prob).all(),'Nonfinite score')
        rows=[]
        for i,frame in enumerate(side['outer']):
            initial=frame['pred']
            pred=[b if keep[i,j] else [*b[:5],float(prob[i,j])] for j,b in enumerate(initial)]
            pred.sort(key=lambda b:-b[5])
            require(Counter(tuple(b[:5]) for b in pred)==Counter(tuple(b[:5]) for b in initial)
                    and [b for b in pred if b[0] in KEEP]==[b for b in initial if b[0] in KEEP],
                    'Changed boxes or protected confidence')
            rows.append(dict(name=frame['name'],pred=pred))
        yield tag,rows


def run():
    os.umask(0o077)
    torch.set_num_threads(1)
    require(not torch.cuda.is_available(),'CPU only')
    RUN.mkdir(mode=0o700)
    event(RUN,'checking',pid=os.getpid(),space=space())
    met.self_test()
    require(sha(ref.G06/'summary.json')==ref.BASE_HASH,'Changed G06')
    code={k:sha(v.HERE/k) for k in FILES}
    plan=dict(code=code,features={str(k):h for k,h in tr.PIN.items()},G06=ref.BASE_HASH,
              labels='v2 only, 5 inner scene groups on source, G06 H12 on opposite target',
              seed=ref.boot.SEED,bootstrap=ref.boot.REPS,protected=list(KEEP),penalty=PENALTY,
              logit_cap=CAP,arms=ARMS,primary='final',full=False,test=False)
    dump(RUN/'plan.json',plan)
    data={k:archives(k) for k in (0,2)}
    require(set(data[0]['scenes']).isdisjoint(data[2]['scenes']),'Outer scene crossover')
    for k,d in data.items():
        model=d['outer_model']
        require(model['names_sha256']==identity(data[2-k]['ds'].names) and model['epoch']==12 and
                model['train_labels']=='v2','G06 wrong source')
    dump(RUN/'sources.json',{str(k):d['sources'] for k,d in data.items()})
    event(RUN,'verified',sources=sha(RUN/'sources.json'))
    done,details={},{}
    for k in (0,2):
        root=RUN/f'f{k}'
        root.mkdir()
        src,dest=data[2-k],data[k]
        models,stats=train(src)
        dump(root/'residual.json',dict(fit=2-k,target=k,stats=stats,models=models))
        details[str(k)]=dict(**stats,fit=2-k,sha256=sha(root/'residual.json'))
        event(RUN,'fitted',target=k,fit=2-k,**stats)
        arms={'H12':ref.save_arm(root,'H12',dest['outer'],k)}
        require(arms['H12']['scores']==dest['baseline'],'H12 changed')
        for tag,rows in render(dest,read(root/'residual.json')['models']):
            arms[tag]=ref.save_arm(root,tag,rows,k)
        done[str(k)]=ref.report(root,dest['ds'],arms)
        event(RUN,'fold_done',fold=k,sha256=done[str(k)])
    require(all(sha(v.HERE/k)==h for k,h in code.items()),'Code drift')
    dump(RUN/'summary.json',dict(finished=now(),plan=plan,folds=done,details=details,
                                 sources=sha(RUN/'sources.json')))
    event(RUN,'completed',sha256=sha(RUN/'summary.json'),space=space())


if __name__=='__main__':
    run()
