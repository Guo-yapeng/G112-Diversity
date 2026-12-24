"""G03 Fold 0 comparisons with a frozen, scene-cross-fitted G01/T08/G02-D control."""
import numpy as np
import dual_validate as dv
import t06_hits as hits
from t12_eval import labels,load_predictions
from t12_views import save_records
import v2_entry as v
from v2_entry import require,sha
from v2_run import read,dump,now,event

CONTROL=v.HERE/'dual_runs/g01_g02_replay_f0_1218_a'
KEY='G01-oldtiles-D'
HASH='82ffef4346e9b9ec1ad026632b4434adefe87322f5c66b6002aa8bd6785ff616'
RULE=dict(match_iou=.60,min_unmatched=.05,max_overlap=.35,unmatched_scale=.20,
          max_box_weight=.20,support_boost=.15,topk=100)
ARMS=('box','support','joint')


def pair(anchor,other):
    a=np.asarray(anchor,dtype=float).reshape(-1,6)
    b=np.asarray(other,dtype=float).reshape(-1,6)
    p,q=a[:,None,1:5],b[None,:,1:5]
    lo=np.maximum(p[...,:2]-.5*p[...,2:],q[...,:2]-.5*q[...,2:])
    hi=np.minimum(p[...,:2]+.5*p[...,2:],q[...,:2]+.5*q[...,2:])
    area=np.maximum(hi-lo,0).prod(-1)
    ov=area/(p[...,2:].prod(-1)+q[...,2:].prod(-1)-area)
    ov*=a[:,None,0]==b[None,:,0]
    match=np.where(ov>=RULE['match_iou'])
    selected={}
    used=set()
    for i in np.argsort(-ov[match],kind='stable'):
        j,k=match[0][i],match[1][i]
        if j not in selected and k not in used:
            selected[j]=k
            used.add(k)
    new=np.flatnonzero((ov.max(0,initial=0)<RULE['max_overlap']) & (b[:,5]>=RULE['min_unmatched']))
    return selected,new


def merge(anchor,other):
    out={k:[] for k in ARMS}
    matches=added=0
    for r,t in zip(anchor,other,strict=True):
        require(r['name']==t['name'],'Frame mismatch')
        a,b=r['pred'],t['pred']
        ok,extra=pair(a,b)
        matches+=len(ok)
        for mode in ARMS:
            pred=[]
            for i,item in enumerate(a):
                box=list(item)
                if i in ok:
                    z=b[ok[i]]
                    if mode!='support':
                        w=RULE['max_box_weight']*z[5]
                        box[1:5]=[(1-w)*x+w*y for x,y in zip(item[1:5],z[1:5])]
                    if mode!='box':
                        box[5]+=RULE['support_boost']*z[5]*box[5]*(1-box[5])
                pred.append(box)
            if mode=='joint':
                pred.extend([*b[j][:5],b[j][5]*RULE['unmatched_scale']] for j in extra)
            pred.sort(key=lambda p:-p[5])
            pred=pred[:RULE['topk']]
            if mode=='joint':
                added+=sum(x[5]*RULE['unmatched_scale']>=pred[-1][5] for x in (b[j] for j in extra))
            out[mode].append(dict(name=r['name'],pred=pred))
    return out,dict(matched=matches,extra_at_cutoff_or_above=added)


def controls():
    require(sha(CONTROL/'summary.json')==HASH==read(CONTROL/'status.json')['sha256'],'Control changed')
    ref=read(CONTROL/'summary.json')['results'][KEY]
    anchor=load_predictions(CONTROL,ref)
    require(dv.score_predictions(anchor,0)==ref['scores'],'Control dual replay failed')
    return anchor,ref['scores']


def self_test():
    r=[dict(name='example',pred=[[0,.5,.5,.2,.2,.6]])]
    t=[dict(name='example',pred=[[0,.52,.5,.2,.2,.8],[2,.5,.5,.2,.2,.6]])]
    out,counts=merge(r,t)
    require(counts['matched']==1 and len(out['joint'][0]['pred'])==2 and
            out['box'][0]['pred'][0][5]==.6 and out['support'][0]['pred'][0][1]==.5,
            'Fusion unit test')
    empty=[dict(name='example',pred=[])]
    require(merge(r,empty)[0]['joint']==r and merge(empty,empty)[0]['joint']==empty,'Empty frames')
    hits.self_test()


def compare(root,result):
    self_test()
    dest=root/'comparison'
    dest.mkdir(exist_ok=True)
    a,base=controls()
    other=load_predictions(root,result)
    require(dv.score_predictions(other,0)==result['scores'],'G03 dual replay failed')
    ds=v.prepared(0,'val')
    refs=labels(ds)
    groups={n:ds.info[n]['scene_group'] for n in ds.names}
    fused,stats=merge(a,other)
    report=dict(control=KEY,control_sha256=HASH,rule=RULE,primary='joint',stats=stats,
                base=base,variants={},started=now())
    for name,rows in [('G03',other),*fused.items()]:
        s=dv.score_predictions(rows,0)
        if name=='G03':
            snap=result['snapshot']
        else:
            p=dest/(name+'.json.gz')
            snap=dict(file=p.name,sha256=sha(p)) if p.exists() else save_records(dest,name,rows)
            require(load_predictions(dest,dict(snapshot=snap,scores=s))==rows,'Fusion snapshot mismatch')
        tallies=hits.compare(a,rows,refs,groups)
        dump(dest/(name+'_hits.json'),tallies)
        delta={}
        for lab,u,w in [('official',s,base),('v2',s['dual']['v2'],base['dual']['v2'])]:
            delta[lab]={k:100*(u[k]-w[k]) for k in dv.KEYS}
            delta[lab]['per_class']={i['name']:100*(i['ap']-j['ap']) for i,j in zip(u['per_class'],w['per_class'])}
        record=dict(scores=s,snapshot=snap,delta_pp=delta,small75=tallies['official']['75']['small'])
        dump(dest/(name+'.json'),record)
        report['variants'][name]=record
        event(root,'scored',variant=name,official=s['map'],v2=s['dual']['v2']['map'],
              small75=record['small75'])
    require(merge(a,other)[0]==fused,'Non-deterministic fusion')
    report['finished']=now()
    dump(dest/'summary.json',report)
    return report
