"""D-FINE evaluation on every official label of the selected v2 scene fold."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import v2_entry as v
from v2_batches import EXPERIMENTS, make_loader, prediction
from v2_metrics import evaluate, self_test

METRIC='v2/COCO101-all12-IoU50:95-top100-per-image-noNMS'
require=v.require


def decode(outputs):
    logits,xywh = outputs['pred_logits'].float(),outputs['pred_boxes'].float()
    require(logits.shape[1:]==(300,12) and xywh.shape[1:]==(300,4),'Invalid detector output')
    require(bool(torch.isfinite(logits).all() & torch.isfinite(xywh).all()), 'Nonfinite predictions')
    lt = (xywh[:,:,:2]-xywh[:,:,2:]/2).clamp(0,1)
    rb = (xywh[:,:,:2]+xywh[:,:,2:]/2).clamp(0,1)
    good = (rb>lt).all(-1)
    score = logits.sigmoid().masked_fill(~good.unsqueeze(-1),-1).flatten(1)
    # Tie order is query, then class, consistent between runs.
    indices = score.argsort(dim=1, descending=True, stable=True)[:,:100]
    query = (indices//12).unsqueeze(-1).expand(-1,-1,2)
    # Reconstruct in double precision to avoid negative corners due to rounding.
    a,b = lt.gather(1,query).double(),rb.gather(1,query).double()
    box = torch.cat(((indices%12).unsqueeze(-1), (a+b)/2, b-a, score.gather(1,indices).unsqueeze(-1)),2)
    return [[[int(c),x,y,w,h,s] for c,x,y,w,h,s in row if s>=0] for row in box.cpu().tolist()]


def official(name):
    return np.loadtxt(v.RAW/'labels'/Path(name).with_suffix('.txt'),encoding='utf-8-sig',
                      dtype=np.float64,ndmin=2).reshape(-1,5)


@torch.inference_mode()
def validate(model, mode, loader, on_batch=None, limit=None, keep_records=False):
    base = loader.dataset.data
    require(base.split=='val' and base.out==v.V2 and loader.dataset.seed is None,'Wrong validation input')
    require(limit is None or 0<limit<=len(base),'Invalid probe size')
    expected = base.names[:limit]
    model.eval()
    records=[]
    for x,targets,meta in loader:
        # Evaluate in FP32 to preserve localization and confidence ordering.
        outputs = prediction(model,x.cuda(non_blocking=True),mode)
        detections = decode(outputs)
        for item, y, preds in zip(meta,targets,detections):
            name=item['name']
            gt=official(name)
            require(np.array_equal(y['labels'].numpy(),gt[:,0]) and
                    np.array_equal(y['boxes'].numpy(),gt[:,1:].astype(np.float32)), 'Wrong official labels')
            records.append(dict(name=name,gt=gt.tolist(),pred=preds))
            if len(records)==len(expected):
                break
        if on_batch and (len(records)%100==0 or len(records)==len(expected)):
            on_batch(len(records))
        if len(records)==len(expected):
            break
    require([r['name'] for r in records]==expected,'Missing, duplicate or reordered validation frames')
    scores=evaluate(records)
    require(scores['invalid_pred']==scores['truncated_pred']==0,'Invalid or excess detector rows')
    scores.update(metric=METRIC, complete_fold=limit is None)
    if limit is None:
        require(all(c['gt']>0 for c in scores['per_class']), 'Missing category in validation')
        require(scores['gt']==sum(int(base.info[n]['raw_boxes']) for n in base.names),'Missing GT')
    if keep_records:
        return scores,records
    return scores


def main():
    from v2_run import verify_run, read_checkpoint, scratch_model, environment
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--checkpoint',choices=['best','last'],default='best')
    args=ap.parse_args()
    environment(42)
    self_test()
    cfg=verify_run(args.run)
    loader=make_loader(v.V2Dataset(cfg['fold'],'val'),cfg['batch'],2,cfg['seed'])
    model=scratch_model()
    state=read_checkpoint(args.run,args.checkpoint,cfg)
    model.load_state_dict(state['ema'],strict=True)
    result=validate(model.cuda(),cfg['mode'],loader)
    print(json.dumps(dict(epoch=state['epoch'],**result),allow_nan=False))


if __name__=='__main__':
    main()
