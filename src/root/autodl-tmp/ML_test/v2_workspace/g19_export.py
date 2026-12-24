"""G19: pooled v2-only training of the two retained ranking strengths for offline inference."""
import g19_quality as q
from earlier_v2_exports import REFERENCE,DS,HEAD,pack
import gc
import os
import numpy as np
from v2_run import read,dump,event,now
from v2_entry import sha,require,HERE

def main():
    os.umask(0o077)
    q.torch.set_num_threads(1)
    root=HERE/'full_runs/g19_export_v2_1218_a'
    root.mkdir(mode=0o700)
    s=read(q.RUN/'summary.json')
    require(s['plan']['code']==sha(HERE/'g19_quality.py') and sha(q.RUN/'summary.json')==read(q.RUN/'status.json')['sha256'],'Experiment not completed')
    event(root,'started')
    sets=[]
    for k in (0,2):
        data=q.r.archives(k)
        x,p,w,y=q.source(data)
        freq=q.Counter(data['scenes'])
        w=np.repeat([1/np.sqrt(freq[z]) for z in data['scenes']],100)*(.1+np.sqrt(p))
        sets.append((x,p,w,y))
        del data
    X,P,W,Y=[np.concatenate([part[j] for part in sets]) for j in range(4)]
    W/=W.mean()
    require(len(Y)==133300,'Fit count')
    del sets
    gc.collect()
    dump(root/'sources.json',dict(validation=sha(q.RUN/'summary.json'),labels='v2',frames=1333,
           source='G04/G05 inner scene-held-out only',code=sha(HERE/'g19_export.py'),
           derived=sha(REFERENCE/'features.json'),submitted=False))
    require(sha(REFERENCE/'tables.npz')==read(REFERENCE/'features.json')['features'],'Feature archive')
    with np.load(REFERENCE/'tables.npz',allow_pickle=False) as f:
        arr={k:f[k] for k in f.files}
    direct,h12=q.pro.predict(arr,DS,np.zeros(len(DS.names),int),12,[HEAD])
    features=q.make_features({'arr':arr,'outer_model':HEAD},direct,h12,False)
    predictions=q.fit_predict(root,(X,P,W,Y),features)
    for k in ['CurveHalf','Curve']:
        pack(root,'G19-'+k,q.rerank(direct,predictions[k]))
    event(root,'complete',submitted=False)

if __name__=='__main__':
    main()
