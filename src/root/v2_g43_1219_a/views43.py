"""Eight-view tile inference. Undo flips and keep coordinates in the original frame."""
from data43 import *
from learn43 import predict
import torch
@torch.inference_mode()
def infer(bank,net,names,tag,ep,start):
    net.eval()
    mark=time.time()
    event('infer',tag=tag,epoch=ep,n=len(names),code=sha(__file__))
    scores,raw,regions=[],[],[]
    with ThreadPoolExecutor(6) as pool:
        def submit(i):
            return [pool.submit(eval_sample,(bank,n,j%4,j>=4)) for n in names[i:i+2] for j in range(8)]
        pending=submit(0)
        for i in range(0,len(names),2):
            if time.time()>start+7100:raise TimeoutError()
            batch=[q.result() for q in pending]
            if i+2<len(names):pending=submit(i+2)
            x=torch.from_numpy(np.stack([u[0] for u in batch])).cuda()
            rect=np.stack([u[1] for u in batch]).reshape(-1,8,4)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out,z=predict(net,x)
            xywh=out['pred_boxes'].float()
            lt=(xywh[:,:,:2]-xywh[:,:,2:]*.5).clamp(0,1)
            rb=(xywh[:,:,:2]+xywh[:,:,2:]*.5).clamp(0,1)
            good=(rb>lt).all(-1)
            rank=out['pred_logits'].float().sigmoid().masked_fill(~good.unsqueeze(-1),-1)
            s,k=rank.flatten(1).topk(40,1)
            q=(k//12).unsqueeze(-1).expand(-1,-1,2)
            a,b=lt.gather(1,q),rb.gather(1,q)
            p=torch.cat(((k%12).unsqueeze(-1),(a+b)*.5,b-a,s.unsqueeze(-1)),2).cpu().numpy().reshape(-1,8,40,6)
            p[:,4:,:,1]=1-p[:,4:,:,1]
            p[:,:,:,1:3]=p[:,:,:,1:3]*rect[:,:,None,2:]+rect[:,:,None,:2]
            p[:,:,:,3:5]*=rect[:,:,None,2:]
            raw.append(p)
            regions.append(rect.astype('f'))
            scores.append(z.float().cpu().numpy().reshape(-1,8,12))
            if i%100==0:event('views',tag=tag,done=i+len(p),seconds=round(time.time()-mark,2))
    arr,roi,pres=map(np.concatenate,(raw,regions,scores))
    assert np.isfinite(arr).all() and np.isfinite(pres).all() and (arr[...,5]>=0).all()
    assert (arr[...,3:5]>0).all() and arr.shape==(len(names),8,40,6)
    path=D/f'{tag}_e{ep}.npz'
    with path.open('xb') as f:np.savez_compressed(f,names=names,pred=arr,roi=roi,pres=pres)
    event('predictions',tag=tag,shape=arr.shape,sha256=sha(path),seconds=round(time.time()-mark,2))

