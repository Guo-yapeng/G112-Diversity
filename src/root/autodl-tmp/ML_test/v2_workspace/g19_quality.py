"""G17 fixed per-class selector and G19 nonlinear quality on v2 training-split archives only."""
import os,sys
from pathlib import Path
from collections import Counter
import gc
import numpy as np
import torch
import g13_rank as r
import g04_protected as pro
import g10_roi as ref
from t12_eval import labels,load_predictions
from v2_run import read,dump,event,now,identity
from v2_entry import require,sha,HERE,V2
sys.path.insert(0,str(Path(os.environ['WORKX'])/'gbm'))
import lightgbm as lgb
from g02_cpu import sigmoid,logit

RUN=HERE/'dual_runs/g17_g19_v2_1218_a'
PARAMS=dict(learning_rate=.055,num_leaves=12,max_depth=5,min_data_in_leaf=105,
            min_sum_hessian_in_leaf=1.5,lambda_l2=7.,feature_fraction=.78,
            num_threads=5,verbosity=-1,seed=42,deterministic=True,force_col_wise=True,
            max_bin=63,boost_from_average=False)
ROUNDS=68
KEEP=(7,11)
ARMS=['Direct12','G17','Mean','Curve','CurveHalf']
G13='da6ddf2a596e726b2fc2e1ea1d9ea81b891953b5b0addf2af3c7ddc95d5a1ba3'

def branch(d,inner):
    ds=d['ds']
    n=len(ds.names)
    if inner:
        groups=d['groups']
        models=d['models']
        known=d['inner']
    else:
        groups=np.zeros(n,int)
        models=[d['outer_model']]
        known=d['outer']
    direct,h=pro.predict(d['arr'],ds,groups,12,models)
    require([f['name'] for f in known]==ds.names and
        np.allclose([f['pred'] for f in known],[f['pred'] for f in h],atol=1e-12,rtol=0),'archive drift')
    return direct,h

def make_features(d,direct,h12,inner):
    # Source features built using out-of-scene G04/G05 calibrators only.
    # Target features built using G06 calibrated on the opposite fold.
    arr=d['arr']
    offset=0
    xx=[]
    for i,counts in enumerate(arr['count']):
        b=[]
        for n in counts:
            b.append({k:vals[offset:offset+n] for k,vals in arr.items() if k!='count'})
            offset+=n
        z=r.tab.describe(b,12)
        model=(d['models'][d['groups'][i]] if inner else d['outer_model'])['model']
        order,p=r.aligned(h12[i],z,model)
        # Recover original anchor IDs for the score-sorted Direct12 candidates.
        pred=np.asarray(direct[i]['pred'],float)
        lookup={}
        for j,t in zip(order,p,strict=True):
            lookup.setdefault(tuple(t[:5]),[]).append(j)
        idx=np.asarray([lookup[tuple(t[:5])].pop(0) for t in pred])
        a=b[0]
        views=a['views']
        edges=a['edge'][idx]
        fine=r.features(pred,idx,z,views,b[2]['pred'])
        extra=np.column_stack((edges.mean(1),edges.min(1),edges.max(1),edges.std(1)))
        xx.append(np.column_stack((fine,z['za'][idx],extra)).astype('f'))
    x=np.concatenate(xx)
    s=np.asarray([t[5] for a in direct for t in a['pred']],float)
    require(len(s)==len(x)==len(direct)*100 and np.isfinite(x).all(),'wrong table')
    return x,s

def source(d):
    direct,h=branch(d,True)
    x,s=make_features(d,direct,h,True)
    hits=[]
    total=0
    for a in direct:
        g=np.loadtxt(V2/'labels'/Path(a['name']).with_suffix('.txt'),encoding='utf-8-sig',ndmin=2).reshape(-1,5)
        total+=len(g)
        hits.append(r.quality(np.asarray(a['pred'],float),g))
    freq=Counter(d['scenes'])
    w=np.repeat([1/np.sqrt(freq[g]) for g in d['scenes']],100)*(.1+np.sqrt(s))
    w/=w.mean()
    y=np.concatenate(hits).astype('f')
    require(total in (4588,4569) and len(y)==len(s),'v2 labels')
    return x,s,w,y

def fit_predict(root,src,target):
    x,s,w,y=src
    X,S=target
    scores=logit(S)
    def learn(tag,target_y,objective):
        dataset=lgb.Dataset(x,label=target_y,weight=w,init_score=logit(s))
        model=lgb.train(dict(**PARAMS,objective=objective),dataset,num_boost_round=ROUNDS)
        # init_score belongs to the dataset, so raw predictions contain only the fitted correction.
        path=root/(tag+'.txt')
        model.save_model(str(path))
        delta=model.predict(X,raw_score=True,num_threads=5)
        reload=lgb.Booster(model_file=str(path))
        require(np.allclose(delta,reload.predict(X,raw_score=True,num_threads=5),atol=1e-12,rtol=0),'model reload')
        return sigmoid(scores+delta.clip(-3,3))
    avg=learn('mean',y.mean(axis=1),'cross_entropy')
    curve=np.column_stack([learn('iou_'+str(50+i*5),y[:,i],'binary') for i in range(10)]).mean(1)
    return {'Mean':avg,'Curve':curve,'CurveHalf':sigmoid((logit(curve)+scores)*.5)}

def g17(k,d,direct):
    folder=r.RUN/f'f{k}'
    summary=read(folder/'summary.json')
    require(sha(folder/'summary.json')==read(r.RUN/'summary.json')['folds'][str(k)],'G13 fold')
    final=load_predictions(folder,summary['arms']['final'])
    rows=[]
    for a,b in zip(direct,final,strict=True):
        boxes=[t for t in a['pred'] if t[0] in KEEP]+[t for t in b['pred'] if t[0] not in KEEP]
        require(a['name']==b['name'] and Counter(tuple(t[:5]) for t in boxes)==Counter(tuple(t[:5]) for t in a['pred']),'G17')
        rows.append(dict(name=a['name'],pred=sorted(boxes,key=lambda t:-t[5])))
    return rows,summary['arms']['final']['scores']

def rerank(direct,p):
    require(len(p)==100*len(direct) and np.isfinite(p).all() and p.min()>=0 and p.max()<=1,'invalid scores')
    return [dict(name=a['name'],pred=sorted([t[:5]+[float(s)] for t,s in zip(a['pred'],prob,strict=True)],
                key=lambda t:-t[5])) for a,prob in zip(direct,p.reshape(-1,100),strict=True)]

def compare(root,d,arms):
    ds=d['ds']
    scene={n:ds.info[n]['scene_group'] for n in ds.names}
    labs=labels(ds)
    ids,w,tot,n,omit=ref.boot.design(scene,labs)
    out=dict(groups=len(ids),valid=n,omissions=len(omit),arms=arms,contrasts={})
    mats={}
    for key,item in arms.items():
        rows=load_predictions(root,item)
        mats[key]=ref.audit.stat(rows,item['scores'],scene,ids,labs,w,tot)
    for key in ARMS[1:]:
        out['contrasts'][key]={lab:ref.boot.contrast(mats[key][lab]-mats['Direct12'][lab],n,omit) for lab in labs}
    dump(root/'summary.json',out)
    return sha(root/'summary.json')

def run():
    os.umask(0o077)
    torch.set_num_threads(1)
    require(not torch.cuda.is_available() and lgb.__version__=='4.6.0','CPU')
    require(sha(r.RUN/'summary.json')==G13 and sha(ref.G06/'summary.json')==ref.BASE_HASH,'source')
    RUN.mkdir(mode=0o700)
    plan=dict(start=now(),code=sha(Path(__file__)),lightgbm=lgb.__version__,params=PARAMS,rounds=ROUNDS,
          threshold_logit_limit=3,selection='CurveHalf primary, Mean and Curve exploratory; G17 fixed',
          baseline='Direct12',arms=ARMS,G13=G13,labels='v2 training folds, 5 inner group folds; both labels only for evaluation',
          test=False,bootstrap=ref.boot.REPS,seed=ref.boot.SEED,targets=[0,2])
    dump(RUN/'plan.json',plan)
    data={k:r.archives(k) for k in [0,2]}
    require(set(data[0]['scenes']).isdisjoint(data[2]['scenes']),'scene overlap')
    digests={}
    for k,d in data.items():
        require(d['sources']==read(r.RUN/'sources.json')[str(k)] and d['outer_model']['train_labels']=='v2'
               and d['outer_model']['names_sha256']==identity(data[2-k]['ds'].names),'crossfold')
    for k,d in data.items():
        root=RUN/f'f{k}'
        root.mkdir()
        direct,h12=branch(d,False)
        joined,old=g17(k,d,direct)
        arms={'Direct12':ref.save_arm(root,'Direct12',direct,k),'G17':ref.save_arm(root,'G17',joined,k)}
        def both(s):return [s,s['dual']['v2']]
        for baseline,combined,previous in zip(both(arms['Direct12']['scores']),both(arms['G17']['scores']),both(old),strict=True):
            for i in range(12):
                expect=(baseline if i in KEEP else previous)['per_class'][i]
                require(expect==combined['per_class'][i],'G17 AP composition')
        src=source(data[2-k])
        dest=make_features(d,direct,h12,False)
        event(root,'fit',source=2-k,held=k,train=src[0].shape,eval_shape=dest[0].shape)
        pred=fit_predict(root,src,dest)
        for tag,values in pred.items():
            arms[tag]=ref.save_arm(root,tag,rerank(direct,values),k)
        meta=dict(feature_shape=src[0].shape,source=2-k,target=k,labels='v2',
                  models={p.name:sha(p) for p in root.glob('*.txt')},sources=d['sources'])
        dump(root/'models.json',meta)
        del pred,src,dest,direct,h12,joined
        gc.collect()
        digests[str(k)]=compare(root,d,arms)
        event(RUN,'fold',k=k,summary=digests[str(k)])
    dump(RUN/'summary.json',dict(plan=plan,finished=now(),folds=digests))
    event(RUN,'completed',sha256=sha(RUN/'summary.json'))

if __name__=='__main__':
    run()
