"""Independent association and v2 training targets for each G04 validation-scene split."""
from pathlib import Path
import numpy as np
import v2_metrics as met
import v2_entry as v
from v2_entry import sha,require
from v2_run import read
import g04_features as f
from g02_cpu import corners,iou,logit

PAIR=.35
MIN_EXTRA=.005


def read_data():
    folder=f.INPUT
    plan=read(folder/'summary.json')
    require(sha(folder/'summary.json')==read(folder/'status.json')['sha256']
            and sha(folder/'features.npz')==plan['sha256']
            and sha(folder/'split.json')==plan['split_sha256']
            and all(sha(v.HERE/n)==h for n,h in plan['files'].items()),'Different feature table')
    ds,scenes,groups=f.verify()
    with np.load(folder/'features.npz',allow_pickle=False) as fp:
        arrays={k:fp[k] for k in fp.files}
    require(np.array_equal(arrays['count'].sum(0),plan['counts']),'Incomplete detector inputs')
    # Only v2 labels, from the competition training split. Official labels are used by the evaluator.
    truth=[]
    for name in ds.names:
        y=np.loadtxt(v.V2/'labels'/Path(name).with_suffix('.txt'),ndmin=2,encoding='utf-8-sig').reshape(-1,5)
        require(len(y)==int(ds.info[name]['output_boxes']),'Changed training GT')
        truth.append(y)
    require(sum(map(len,truth))==4588,'Wrong v2 labels')
    return arrays,ds,scenes,groups,truth


def match(a,b):
    ov=iou(a,b)*(a[:,0,None]==b[None,:,0])
    # No learned ranking or labels here. One-to-one, prefer aligned, confident candidates.
    pairs=[]
    seen=set()
    js,ks=np.where(ov>=PAIR)
    weight=ov[js,ks]*(.6+.4*np.sqrt(a[js,5]*b[ks,5]))
    for h in np.argsort(-weight,kind='stable'):
        j,k=js[h],ks[h]
        if j not in seen and ~k not in seen:
            pairs.append((j,k))
            seen.update((j,~k))
    free=(ov.max(0,initial=0)<PAIR)&(b[:,5]>=MIN_EXTRA)
    return np.asarray(pairs,int).reshape(-1,2),ov,np.flatnonzero(free)


def properties(p,q,block,ov):
    n=len(p)
    # Native frame geometry, confidence and within-frame competition.
    size=p[:,3:5]*[1536,864]
    c=corners(p)
    border=(np.minimum(c,1-c)/(p[:,[3,4,3,4]]+.0001)<.04)
    own=iou(p,p)
    np.fill_diagonal(own,0)
    cls=p[:,0,None]==p[None,:,0]
    rank=(q[None,:,5]*ov)
    stronger=(p[None,:,5]>p[:,5,None])
    core=np.column_stack([p[:,5],logit(p[:,5]),np.log(size.clip(.1)),np.log(size[:,0]/size[:,1]),
          border.sum(1),np.eye(12)[p[:,0].astype(int)],(own*cls).max(1,initial=0),
          (own*cls*stronger).max(1,initial=0),(own*cls*p[None,:,5]).max(1,initial=0),
          (own*~cls*p[None,:,5]).max(1,initial=0),ov.max(1,initial=0),rank.max(1,initial=0),
          (q[None,:,5]*(ov>.5)).max(1,initial=0),(rank*ov).max(1,initial=0),
          (ov>.45).sum(1)])
    view=block['views']
    support,conf=view[:,:,0],view[:,:,1]
    info=[]
    for sl in [slice(0,4),slice(4,None)]:
        g,h=support[:,sl],conf[:,sl]
        info.extend([g.mean(1),g.min(1),h.mean(1),h.max(1),h.std(1), (g*h).mean(1)])
    return np.column_stack([core,*info,block['contrast'],support[:,:4],conf[:,:4]]).astype('f')


def sides(x,y,ix,iy,za,zb,ov):
    a,b=x['pred'][ix],y['pred'][iy]
    pa,pb=corners(a),corners(b)
    size=a[:,[3,4,3,4]]
    delta=(pb-pa)/size
    signs=np.array([-1.,-1.,1.,1.])
    attrs=[]
    for z in [x['views'][ix],y['views'][iy]]:
        cc=z[:,:,2:4]; half=z[:,:,4:6]*.5
        c=np.concatenate([cc-half,cc+half],2)
        da=np.abs(c-pa[:,None,:])/size[:,None,:]
        db=np.abs(c-pb[:,None,:])/size[:,None,:]
        for sl in [slice(None,4),slice(4,None)]:
            reliable=(z[:,sl,0]>.35)*(.05+z[:,sl,1])
            w=reliable[:,:,None]/reliable.sum(1)[:,None,None].clip(.01)
            attrs.extend([(w*da[:,sl]).sum(1),(w*db[:,sl]).sum(1),
                          (w*(da[:,sl]-db[:,sl])).sum(1)])
    ea,eb=x['edge'][ix],y['edge'][iy]
    ratio=(b[:,3:5]/a[:,3:5])
    # A shared regressor sees each edge in its local outward direction.
    side=np.concatenate([np.stack([delta*signs,abs(delta),*attrs],2),
             ea[:,:,:9],eb[:,:,:9],eb[:,:,:9]-ea[:,:,:9],ea[:,:,-2:],
             np.broadcast_to(np.eye(4),(len(a),4,4))],2)
    common=np.column_stack([za[ix,:27],zb[iy,:2],ov[ix,iy],ratio,
             np.abs(delta).max(1),np.abs(delta).mean(1),a[:,5]-b[:,5],
             za[ix,27:39],zb[iy,27:39],side[:,:,:14].mean(1),
             (eb[:,:,3:6]-ea[:,:,3:6]).mean(1)])
    return common.astype('f'),side.astype('f')


def describe(block,epoch):
    a=block[0];b=block[1 if epoch==12 else 2]
    p,q=a['pred'],b['pred']
    pairs,ov,extra=match(p,q)
    ix,iy=pairs.T
    za=properties(p,q,a,ov)
    zb=properties(q,p,b,ov.T)
    common,side=sides(a,b,ix,iy,za,zb,ov)
    return dict(a=p,b=q,ix=ix,iy=iy,extra=extra,za=za,zb=zb[extra],common=common,side=side)


def targets(z,truth):
    a,b=z['a'],z['b']
    ix,iy,extra=z['ix'],z['iy'],z['extra']
    # Use the evaluator's one-to-one assignments at all 10 IoUs for confidence.
    candidates=np.concatenate((a,b[extra]))
    qual=np.zeros(len(candidates))
    for k in np.unique(candidates[:,0]):
        i=candidates[:,0]==k
        qual[i]=met._match(candidates[i],truth[truth[:,0]==k]).mean(1)
    gt=np.zeros((len(ix),4));hit=np.zeros(len(ix),bool)
    gain=np.zeros(len(ix))
    if len(truth) and len(ix):
        aa,bb=a[ix],b[iy]
        mask=aa[:,None,0]==truth[None,:,0]
        qa,qb=iou(aa,truth)*mask,iou(bb,truth)*mask
        similarity=np.maximum(qa,qb)
        # Fitting target ownership is defined only on the training side of each fold.
        best=(qa+qb).argmax(1)
        r=np.arange(len(ix))
        hit=(similarity[r,best]>=.50)&(np.minimum(qa[r,best],qb[r,best])>=.25)
        gain=qb[r,best]-qa[r,best]
        gt=corners(truth[best])
    return dict(quality=qual[:len(a)],novel=qual[len(a):],gt=gt,positive=hit,gain=gain)


def tables(arrays,truth,epoch):
    blocks=[]
    offset=0
    for sizes,y in zip(arrays['count'],truth,strict=True):
        frame=[]
        for n in sizes:
            frame.append({k:v[offset:offset+n] for k,v in arrays.items() if k!='count'})
            offset+=n
        z=describe(frame,epoch)
        z.update(targets(z,y))
        blocks.append(z)
    require(offset==len(arrays['pred']),'Unaligned features')
    full={k:np.concatenate([row[k] for row in blocks]) for k in blocks[0]}
    for key,alias in [('a','a'),('ix','pair'),('extra','extra')]:
        full['frame_'+alias]=np.repeat(np.arange(len(blocks)),[len(z[key]) for z in blocks])
    full['id_a']=np.concatenate([row['ix']+i*100 for i,row in enumerate(blocks)])
    full['other']=np.concatenate([row['b'][row['iy']] for row in blocks])
    full['unmatched']=np.concatenate([row['b'][row['extra']] for row in blocks])
    require(all(np.isfinite(x).all() for x in full.values()) and
            len(np.unique(full['id_a']))==len(full['ix']),'Invalid or duplicate pairs')
    return full
