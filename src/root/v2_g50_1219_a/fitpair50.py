"""G50-B: joint supervision of trust in reflected visual evidence, no holdout fitting."""
from train50 import *
from paired50 import ARMS,PairedHead,retrieve
from predict50 import forward,collect

ROOT=D/'paired'
BS=48
NE=8
SOURCES=['stem50.py','train50.py','model50.py','mirror50.py','paired50.py','fitpair50.py']

@torch.no_grad()
def paired_data(tag,names):
    d=cache_read(tag,names,300)
    path=OUT/(tag+'_peer.pt')
    records=[json.loads(s) for s in (D/'mirror.log').read_text().splitlines() if s.startswith('{')]
    info=next(r['artifact'] for r in records if r.get('event')=='saved' and r['tag']==tag)
    assert sha(path)==info[1]
    other=torch.load(path,map_location='cpu',weights_only=True)
    assert other['names']==names and other['code']==sha(D/'mirror50.py')
    parts=[]
    for j in range(0,len(names),24):
        s=slice(j,j+24);x=gpu(grab(d,s));peer=gpu(grab(other['data'],s))
        mem=retrieve(x,peer)
        merged={**x,**mem}
        if tag=='train':
            idx=x['logits'].amax(-1).argsort(1,descending=True)[:,:NQ]
            merged={k:v[torch.arange(len(v),device='cuda')[:,None],idx] for k,v in merged.items()}
        parts.append(merged)
    out={k:torch.cat([p[k] for p in parts]) for k in parts[0]}
    assert all(torch.isfinite(t).all() for t in out.values())
    event('memory',tag=tag,n=len(names),shape=list(out['query'].shape))
    return out

def criterion(d,y,p):
    # Bound the two residual paths to learned, nonnegative cross-view gains.
    q=y['iou'];t=y['cls'];prob=d['logits'].sigmoid()
    w=torch.where(t>0,.6+.4*t,.002+prob.pow(1.25))
    bce=F.binary_cross_entropy_with_logits(p['pred_logits'],t,reduction='none')
    cls=((bce+.018*(p['alpha']-.4).square())*w).sum()/w.sum().clamp_min(1)
    err=(corners(p['pred_boxes']).clamp(0,1)-y['loc'])/sizes(d['box']).repeat(1,1,2)
    box=F.smooth_l1_loss(err,torch.zeros_like(err),beta=.012,reduction='none')
    weight=(q.square()*(q>=.4)).unsqueeze(-1)
    loc=((box+.002*(p['beta']-.4).square())*weight).mean(-1).sum()/weight.sum().clamp_min(1)
    return cls+5.*loc,torch.stack([cls.detach(),loc.detach()])

@torch.no_grad()
def check(net,data):
    net.eval();x=grab(data,slice(0,3));p=net(x)
    assert all(torch.isfinite(t).all() for t in p.values())
    mute=net(x,cls_gain=0.,loc_gain=0.)
    for k,v in [('pred_logits','logits'),('pred_boxes','box')]:assert torch.equal(mute[k],x[v])
    torch.testing.assert_close(p['gate'].sum(2),torch.ones_like(p['gate'][:,:,0]))
    x['quality']=x['quality'].clone();x['quality'][:,:,1:]=0.
    off=net(x);assert not off['gate'][:,:,1:].any()
    gap=float((p['gate'][...,0]-p['gate'][...,1]).abs().mean())
    assert (gap>0)==(net.mode=='dual')
    return dict(identity=True,gate_gap=gap,alpha=float(p['alpha'].mean()),beta=float(p['beta'].mean()))

def fit(mode,seed,data,targets,folder):
    tic=time.time();r.seed_all(seed)
    net=PairedHead(mode).cuda();net.train()
    shadow=copy.deepcopy(net).requires_grad_(False).eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
    rng=np.random.default_rng(seed);h=hashlib.sha256()
    n=len(a.TR);steps=NE*math.ceil(n/BS);step=0
    for epoch in range(NE):
        order=rng.permutation(n);h.update(order.tobytes());losses=[]
        for j in range(0,n,BS):
            ids=torch.from_numpy(order[j:j+BS]).cuda();x=grab(data,ids);y=grab(targets,ids)
            step+=1;opt.param_groups[0]['lr']=.0015*min(step/12.,1.)*(.55+.45*math.cos(math.pi*step/steps))
            opt.zero_grad(set_to_none=True)
            p=net(x);obj,stats=criterion(x,y,p);obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.35,error_if_nonfinite=True)
            if step==5:
                grad=[float(module[-1].weight.grad.norm()) for module in (net.sc,net.geo,net.r)]
                assert min(grad[:2])>0 and (grad[-1]>0)==(mode!='blind');event('grad',mode=mode,grad=grad)
            opt.step();losses.append(stats)
            with torch.no_grad():torch._foreach_lerp_(list(shadow.parameters()),list(net.parameters()),max(.05,7/(step+7)))
        event('train',mode=mode,seed=seed,epoch=epoch+1,loss=torch.stack(losses).mean(0).tolist(),sec=round(time.time()-tic,1))
    checks=check(shadow,data)
    meta=dict(mode=mode,seed=seed,order=h.hexdigest(),epochs=NE,steps=step,train=n,params=sum(p.numel() for p in net.parameters()),
              source={k:sha(D/k) for k in SOURCES},checks=checks)
    rec=dump(folder/f'{mode}_{seed}.pt',dict(info=meta,state=shadow.state_dict()))
    event('fit',mode=mode,seed=seed,checks=checks,artifact=rec)
    return meta

def train(folder):
    folder.mkdir(exist_ok=False)
    data=paired_data('train',a.TR)
    labels=read_labels(a.TR);assert sum(map(len,labels))==9910
    y=gpu(supervision({k:data[k].cpu() for k in ('box','logits')},labels))
    records=[]
    for seed in SEEDS:
        trial=[fit(m,seed,data,y,folder) for m in ARMS]
        assert len({(t['order'],t['steps'],t['params']) for t in trial})==1
        records+=trial
    with (folder/'receipt.json').open('x') as file:json.dump(records,file,indent=2)

def build(folder,modes=ARMS):
    heads={'static':[PairedHead('static').eval().cuda()]}
    for mode in modes:
        heads[mode]=[]
        for seed in SEEDS:
            ck=torch.load(folder/f'{mode}_{seed}.pt',map_location='cpu',weights_only=True)
            meta=ck['info'];assert meta['mode']==mode and meta['seed']==seed
            assert all(sha(D/k)==h for k,h in meta['source'].items())
            head=PairedHead(mode);head.load_state_dict(ck['state'],strict=True)
            heads[mode].append(head.eval().cuda())
    return heads

@torch.no_grad()
def predict(folder):
    d=paired_data('val',a.VAL);heads=build(folder);chunks=[]
    static={'static':heads.pop('static')}
    for i in range(0,len(a.VAL),32):
        x=grab(d,slice(i,i+32))
        z=forward(x,heads);control=forward(x,static,individual=False)
        assert np.array_equal(z['base'],control['base'])
        z.update(control);chunks.append(z)
    collect(chunks,a.VAL,folder/'val.npz')

if __name__=='__main__':
    lock=start()
    if 'predict' not in sys.argv:train(ROOT)
    predict(ROOT);event('done')
