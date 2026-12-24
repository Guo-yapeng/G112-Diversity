"""G28-A. Offline Fold 0 sign audit, no fitting or test inputs.

Usage: python -u g28_a.py /absolute/new/folder
       python -B g28_a.py --self-test
All per-candidate records and contact sheets are private validation diagnostics.
No GT-informed predictions are exported. The gallery uses v2 labels only.
"""
import argparse
import csv
import json
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

import g27_mix as mix
import v2_metrics as met

PAIR = '4ec0c7554ff9b60d7dcb76c16da1d515a2cef9112b021f335a74ef71ba1f4377'
VALID = 'eac3fd89878394d6b685b9bb124bdd4f0d233a4fd9060bfedeb87e6672b000cd'
EVIDENCE = '4527b89f27db28e24f93a22e88adb494357274f9c32438447cfcfda2fcefbca5'
CODE = {'t12_fusion.py':'9ea33c22306a5bbe3f9647d84c4e3ad21469ffe1d46cabec24d75b15ce74df11',
        'v2_metrics.py':'c0771a7b206546a4bddbe56cd183c1163f9b54742a7eec4653e60bc2f596a608'}
SIGN = 4
BUCKETS = ('matched', 'duplicate', 'cross_class', 'offset', 'review')
RULE = dict(sign=SIGN, score=.25, iou=.60, minimum=.08, views=['native','flip','tiles'],
            assignment='G25-A all same-class predictions, descending score, greedy one-to-one at IoU 0.50',
            priority=list(BUCKETS), duplicate='unmatched, sign IoU >= .50 already claimed',
            cross_class='no sign IoU >= .50, other class IoU >= .50',
            offset='remaining with sign IoU >= .10, below .50',
            review='remaining unmatched, no presumption of missing GT or true background',
            counterfactual='Demote only designated candidates to score zero. Re-evaluate full fold. Do not add deltas.')


def assignment(p, gt):
    """Return the winning label index for each predicted sign. Resolve ties as in v2_metrics."""
    b = p[:, None, 1:5]
    y = gt[None, :, 1:5]
    lo = np.maximum(b[..., :2]-b[..., 2:]/2, y[..., :2]-y[..., 2:]/2)
    hi = np.minimum(b[..., :2]+b[..., 2:]/2, y[..., :2]+y[..., 2:]/2)
    inter = (hi-lo).clip(0).prod(2)
    union = b[..., 2:].prod(axis=2)+y[..., 2:].prod(axis=2)-inter
    ov = np.divide(inter, union, out=np.zeros_like(inter), where=union>0)
    same = gt[:,0]==SIGN
    avail = same.copy()
    index = np.full(len(p),-1,int)
    for i in range(len(p)):
        options = np.flatnonzero(avail & (ov[i]>=.5))
        if len(options):
            j = options[::-1][ov[i, options[::-1]].argmax()]
            index[i] = j
            avail[j] = False
    hit = met._match(p, gt[same])
    assert np.array_equal(index >= 0, hit[:,0])
    return ov, index, hit


def attribution(y, overlap, winning):
    def best(mask):
        keys = np.flatnonzero(mask)
        if not len(keys):
            return -1, 0.
        k = int(keys[::-1][overlap[keys[::-1]].argmax()])
        return k, float(overlap[k])
    same, s = best(y[:,0]==SIGN)
    other, d = best(y[:,0]!=SIGN)
    if winning >= 0:
        tag = 'matched'
    elif s >= .50:
        tag = 'duplicate'
    elif d >= .50:
        tag = 'cross_class'
    elif s >= .10:
        tag = 'offset'
    else:
        tag = 'review'
    return dict(bucket=tag, winning_line=int(winning)+1, sign_line=same+1, sign_iou=s,
                other_line=other+1, other_iou=d, other_id=int(y[other,0]) if other>=0 else -1)


def collect(ds, rows, peers, truth):
    items, frames = [], []
    counts = np.zeros((4,5),dtype=int)
    for name,r,(pair,tiles) in zip(ds.names,rows,peers,strict=True):
        assert name == r['name'] and len(pair)==2
        p,invalid,truncated = met._predictions(r['pred'])
        assert not invalid and not truncated and len(p)==100 and np.array_equal(p,mix.array(r['pred']))
        # G27 computed matches before confidence filtering. Compute them the same way here.
        focus = np.flatnonzero(np.isin(p[:,0],mix.TARGET))
        support = np.stack([mix.support(p[focus],mix.array(v),RULE['iou'])[0]
                            for v in [*pair,tiles]],axis=1)
        ix = p[focus,0]==SIGN
        pos = focus[ix]
        q = p[pos]
        vals = support[ix]
        z = (vals>=RULE['minimum']).sum(axis=1)
        high = q[:,5]>=RULE['score']
        g = np.array(truth[name],float).reshape(-1,5)
        ov, index, hit = assignment(q,g)
        np.add.at(counts,z,np.column_stack([np.ones(len(q),int),hit[:,0],high,high&hit[:,0],high&hit[:,5]]))
        frames.append(dict(name=name,pred=p,gt=g))
        for j in np.flatnonzero(high & (z==3)):
            item = attribution(g,ov[j],index[j])
            owner = 0
            if item['bucket']=='duplicate':
                who, = np.flatnonzero(index==item['sign_line']-1)
                assert who < j
                owner = int(pos[who])+1
            items.append(dict(name=name,scene=ds.info[name]['scene_group'],rank=int(pos[j])+1,
                              score=float(q[j,5]),xywh=q[j,1:5].tolist(),evidence=vals[j].tolist(),
                              tp75=bool(hit[j,5]),threshold_hits=int(hit[j].sum()),prior_owner_rank=owner,**item))
    return frames,items,counts.tolist()


def effects(frames,items,expected):
    """Ground-truth-assisted sensitivity check. Store metrics only."""
    output = {}
    for kind in ('base',*BUCKETS[1:],'all_unmatched'):
        selected = [r for r in items if r['bucket']==kind or
                    (kind=='all_unmatched' and r['bucket']!='matched')]
        drop = {}
        for item in selected:
            drop.setdefault(item['name'],[]).append(item['rank']-1)
        records = []
        for row in frames:
            if row['name'] not in drop:
                records.append(row)
            else:
                p = row['pred'].copy()
                p[drop[row['name']],5] = 0.
                records.append(dict(row,pred=p))
        s = met.evaluate(records)
        assert s['images']==667 and s['pred']==66700 and not (s['invalid_pred'] or s['truncated_pred'])
        if kind=='base':
            assert s['per_class']==expected['per_class'] and abs(s['map']-expected['map'])<1e-12
        assert all(a==b for i,(a,b) in enumerate(zip(s['per_class'],expected['per_class'],strict=True)) if i!=SIGN)
        label = s['per_class'][SIGN]
        output[kind] = dict(n=len(selected),map_pct=s['map']*100,delta_pp=(s['map']-expected['map'])*100,
                            sign_delta_pp=(label['ap']-expected['per_class'][SIGN]['ap'])*100,
                            sign_ap=label['ap']*100, sign_ap50=label['ap50']*100, sign_ap75=label['ap75']*100)
    return output


def aggregate(items):
    cnt = Counter(r['bucket'] for r in items)
    return dict(total=len(items),unmatched=len(items)-cnt['matched'],images=len(set(r['name'] for r in items)),
                scenes=len(set(r['scene'] for r in items)),**{b:cnt[b] for b in BUCKETS})


def private_csv(dest,rows):
    with dest.open('x',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gallery(dest,items,truth,root):
    """Show an untouched close crop and an annotated wider crop for each held-out prediction."""
    import cv2 as cv
    cv.setNumThreads(1)
    out = dest/'sheets'
    out.mkdir(mode=0o700)
    w,h = 220,190
    cell = 2*w+6
    ch = h+44
    cols,rows = 3,4
    page_size = cols*rows
    border = (38,39,43)
    white = (239,241,245)
    pink = (230,65,255)
    green = (70,241,98)
    yellow = (45,227,255)
    @lru_cache(maxsize=4)
    def load(n):
        assert Path(n).name==n and n in truth and (root/n).resolve().parent==root
        pic = cv.imread(str(root/n),cv.IMREAD_COLOR)
        assert pic is not None
        return pic
    def draw(pic,r,scale,show):
        sy,sx = pic.shape[:2]
        size = np.array([sx,sy])
        xy,wh = (np.asarray(r['xywh']).reshape(2,2)*size)
        factor = min(w/max(wh[0]*scale,50),h/max(wh[1]*scale,50))
        center = np.array([w/2,h/2])
        shift = center-factor*xy
        canvas = cv.warpAffine(pic,np.array([[factor,0,shift[0]],[0,factor,shift[1]]]),(w,h),
                               flags=cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT,borderValue=border)
        def box(p,color,width):
            pos,side = np.array(p).reshape(2,2)*size
            a,b = np.rint(np.array([pos-side/2,pos+side/2])*factor+shift).astype(int)
            cv.rectangle(canvas,tuple(a),tuple(b),color,width,cv.LINE_AA)
        if show:
            for i,g in enumerate(truth[r['name']],1):
                if g[0]==SIGN:
                    box(g[1:],green,2 if i in (r['sign_line'],r['winning_line']) else 1)
                elif i==r['other_line'] and r['other_iou']>=.10:
                    box(g[1:],yellow,1)
            box(r['xywh'],pink,1)
        return canvas
    files = []
    for start in range(0,len(items),page_size):
        page = np.full((ch*rows+32,cols*cell,3),border,np.uint8)
        cv.putText(page,'G28-A   v2 validation   |   clean crop   /   context: magenta prediction, green sign GT, yellow overlapping other GT',
                   (10,22),cv.FONT_HERSHEY_SIMPLEX,.50,white,1,cv.LINE_AA)
        filename = f'sign_{start//page_size+1:02d}.jpg'
        for j,r in enumerate(items[start:start+page_size]):
            r.update(sheet=filename,slot=j+1)
            x = (j%cols)*cell
            y = (j//cols)*ch+32
            src = load(r['name'])
            page[y+42:y+42+h,x:x+w] = draw(src,r,1.35,False)
            page[y+42:y+42+h,x+w+2:x+2*w+2] = draw(src,r,3.5,True)
            top = f"{r['id']}   {r['bucket']}   p={r['score']:.3f}   signIoU={r['sign_iou']:.3f}"
            bottom = f"{r['scene']}   other={r['other_id']}   IoU={r['other_iou']:.3f}"
            for line,s in enumerate((top,bottom)):
                cv.putText(page,s,(x+4,y+15+line*18),cv.FONT_HERSHEY_SIMPLEX,.46,white,1,cv.LINE_AA)
        assert cv.imwrite(str(out/filename),page,[cv.IMWRITE_JPEG_QUALITY,92])
        files.append(filename)
    return files

def run(dest,render):
    from v2_entry import HERE,INPUT_HASH,RAW,prepared,sha
    from v2_run import event,dump,now,identity
    from t12_eval import labels,load_predictions
    import dual_validate as dv
    import g27_views as v
    import torch
    torch.set_num_threads(1)
    ds = prepared(0,'val')
    train = prepared(0,'train')
    scenes = {ds.info[n]['scene_group'] for n in ds.names}
    assert ds.split=='val' and len(ds.names)==667 and len(scenes)==291
    assert not scenes.intersection(train.info[n]['scene_group'] for n in train.names)
    labs = labels(ds)
    pair = Path(os.environ['G26'])/'paired'
    special = v.O/os.environ.get('V27','val')
    recorded = v.O/'ev1'
    assert sha(pair/'summary.json')==PAIR and sha(special/'summary.json')==VALID
    assert sha(recorded/'summary.json')==EVIDENCE
    a = v.checked(pair)
    views = v.checked(special)['plan']
    ref = v.checked(recorded)
    rule = ref['plan']['rule']
    assert ref['plan']['v2']==INPUT_HASH==views['rule']['v2']
    assert views['names']==identity(ds.names) and views['fold']==0 and not views['test']
    assert views['checkpoint']['epoch']==8 and views['checkpoint']['step']==672
    assert ref['plan']['matched'] and ref['plan']['source']==VALID and ref['plan']['pair']==PAIR
    assert rule['ids']==list(mix.TARGET) and all(rule[k]==RULE[k] for k in ('iou','minimum'))
    assert rule['high_cut']==RULE['score']
    code = dict(CODE,**{'g27_views.py':views['code'],'g27_mix.py':ref['plan']['mix'],
                        't09_tiles.py':views['geometry']})
    assert all(sha(HERE/k)==v0 for k,v0 in code.items())
    assert a['exact'] and a['plan']['rule']['base']=='G25-A-L70-Large'
    hashes = {k:dv.digest(list(truth.items())) for k,truth in labs.items()}
    assert hashes==a['plan']['label_hashes']
    baseline = a['arms']['control']
    assert baseline['scores']['dual']['fold']==0
    rows = load_predictions(pair,baseline)
    peers = v.val_views(special,ds.names)
    plan = dict(start=now(),script=sha(Path(__file__).resolve()),code=code,rule=RULE,v2=INPUT_HASH,
                pair=PAIR,views=VALID,evidence=EVIDENCE,baseline=baseline['snapshot'],fold=0,
                images=667,scenes=291,label_hashes=hashes,training=False,test=False,
                private_review=render,diagnostic_only=True)
    dump(dest/'plan.json',plan)
    event(dest,'loaded',images=len(rows),fold=0)
    metrics,items,positions,scene_summary = {},{},None,[]
    for lab,truth in labs.items():
        frames,records,bins = collect(ds,rows,peers,truth)
        assert bins==ref['bins'][lab]['classes']['sign'] and bins[3]==[1288,136,239,94,78]
        count=aggregate(records)
        assert count['total']==239 and count['matched']==94 and count['unmatched']==145
        assert sum(r['tp75'] for r in records)==78
        aligned=[(r['name'],r['rank']) for r in records]
        assert len(set(aligned))==239 and (positions is None or positions==aligned)
        positions=aligned
        expected=baseline['scores'] if lab=='official' else baseline['scores']['dual']['v2']
        assert expected['gt']==dict(v2=4588,official=4608)[lab]
        impact=effects(frames,records,expected)
        by_scene={s:aggregate([r for r in records if r['scene']==s]) for s in sorted(scenes)}
        assert sum(r['total'] for r in by_scene.values())==239
        scene_summary.extend(dict(labels=lab,scene=k,**r) for k,r in by_scene.items())
        metrics[lab]=dict(counts=count,bins=bins,impact=impact,
                          by_scene={k:r for k,r in by_scene.items() if r['total']})
        items[lab]={(r['name'],r['rank']):r for r in records}
        event(dest,'diagnosed',labels=lab,counts=count,
              changes={k:round(val['delta_pp'],5) for k,val in impact.items()})
    private_csv(dest/'scenes.csv',scene_summary)
    report=[]
    idx=Counter()
    for key in positions:
        rec=items['v2'][key]
        other=items['official'][key]
        assert (rec['xywh'],rec['score'],rec['evidence'])==(other['xywh'],other['score'],other['evidence'])
        prefix='M' if rec['bucket']=='matched' else 'U'
        idx[prefix]+=1
        report.append(dict(id=f'{prefix}{idx[prefix]:03}',**rec,official_bucket=other['bucket'],
                    official_winning_line=other['winning_line'],official_sign_iou=other['sign_iou'],
                    official_other_iou=other['other_iou'],official_other_id=other['other_id']))
    report.sort(key=lambda r:(r['bucket']=='matched',r['id']))
    sheets=gallery(dest,report,labs['v2'],RAW/'visible') if render else []
    dump(dest/'candidates.json',report)
    private_csv(dest/'candidates.csv',report)
    artifacts={f:sha(dest/f) for f in ['plan.json','candidates.csv','candidates.json','scenes.csv',
                                      *['sheets/'+f for f in sheets]]}
    summary=dict(plan=plan,results=metrics,artifacts=artifacts,finished=now(),
                 bucket_mismatches=sum(r['bucket']!=r['official_bucket'] for r in report))
    dump(dest/'summary.json',summary)
    event(dest,'complete',sha256=sha(dest/'summary.json'),sheets=len(sheets))


def self_test():
    pred=np.array([[4,.2,.2,.1,.1,.99],[4,.2,.2,.1,.1,.94],[4,.6,.5,.12,.1,.85],
                   [4,.7,.8,.1,.1,.81],[4,.11,.93,.02,.03,.75]])
    truth=np.array([[4,.2,.2,.1,.1],[2,.6,.5,.12,.1],[4,.75,.8,.1,.1]])
    ov,ix,_=assignment(pred,truth)
    assert [attribution(truth,o,k)['bucket'] for o,k in zip(ov,ix)]==list(BUCKETS)
    ov,ix,_=assignment(pred,np.empty((0,5)))
    assert (ix==-1).all() and ov.shape==(5,0)
    assert attribution(np.empty((0,5)),ov[0],ix[0])['bucket']=='review'
    ov,ix,_=assignment(pred[:2],np.repeat(truth[:1],2,axis=0))
    assert ix.tolist()==[1,0]
    assert assignment(pred[:0],truth)[0].shape==(0,len(truth))
    mix.self_test()
    print('G28-A attribution and matching self-test passed')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path,nargs='?')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--no-sheets',action='store_true')
    args=parser.parse_args()
    self_test()
    if not args.self_test:
        if args.output is None or not args.output.is_absolute() or args.output.resolve()!=args.output:
            parser.error('Pass an absolute new local directory')
        dest=args.output
        os.umask(0o077)
        dest.mkdir(mode=0o700,parents=True,exist_ok=False)
        os.environ['CUDA_VISIBLE_DEVICES']='-1'
        from v2_run import event
        event(dest,'checking')
        try:
            run(dest,not args.no_sheets)
        except BaseException as exc:
            event(dest,'failed',error=repr(exc))
            raise
