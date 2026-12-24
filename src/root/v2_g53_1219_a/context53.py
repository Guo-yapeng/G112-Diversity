"""Train-only object memory. Registration, shortlist and matching observations are label-free."""
from store53 import *
from functools import lru_cache
from model50 import corners
PIN='3f49c18c2b7e4ee4c82fd6b56b604187ce7ccbe2fde040e7c35845d3ef9f3b6e'
GRAY=D.parent/'v2_g38_1219_a/gray.npy'
@lru_cache(None)
def geo():
    assert sha(D/'warps.npz')==PIN
    with np.load(D/'warps.npz') as f:g=dict(f)
    ids=g['names'].tolist();g['index']={n:i for i,n in enumerate(ids)};g['lookup']={(ids[i],ids[j]):u for u,(i,j) in enumerate(g['pairs'])}
    return g
def nominees(tag,ns,query,negative=False):
    s=roster(tag);lib=s['train'];known=set(lib);dst={n:i for i,n in enumerate(ns)};g=geo();r=[];u=[];valid=[]
    assert (set(ns)==known|set(s['val'])) and len(dst)==len(ns) and not known&set(s['val'])
    if negative:
        assert tag!='TestFull' and set(query)<=set(s['val'])
        with (G52/f'links_{tag}.csv').open(encoding='utf-8-sig') as f:neg={row['image']:row for row in csv.DictReader(f)}
    for n in query:
        links=s['refs'][n];real=[p[0] for p in links[:3]];refs=real
        if negative and real:
            assert neg[n]['matched'].split('|')==real
            refs=neg[n]['random'].split('|');assert not set(refs)&{v[0] for v in links}
        assert len(refs)==len(real) and set(refs)<=known and n not in refs
        dummy=lib[int(lib[0]==n)];assert dummy!=n
        r.append([dst[j] for j in refs]+[dst[dummy]]*(3-len(real)))
        u.append([g['lookup'][n,j] for j in real]+[0]*(3-len(real)));valid.append([True]*len(real)+[False]*(3-len(real)))
    valid=np.array(valid);u=np.array(u)
    assert np.array_equal(valid.any(1),active(tag,query))
    return dict(src=np.array([dst[n] for n in query]),ref=np.array(r),mask=valid,H=g['H'][u],corr=g['corr'][u].astype('f'),inlier=g['inliers'][u].astype('f'),err=g['error'][u].astype('f'),pts=g['pts'][u])
def physical(b,gray):
    B,N=b.shape[:2];v=b[...,:2];size=b[...,2:].clamp_min(.003);t=b.new_tensor([-.42,-.21,0,.21,.42]);offset=torch.cartesian_prod(t,t)
    grid=v.unsqueeze(2)+size.unsqueeze(2)*offset
    def sample(x):return F.grid_sample(gray,x.reshape(B,N,-1,2)*2-1,mode='bilinear',padding_mode='border',align_corners=False).squeeze(1)
    patch=sample(grid);patch=F.normalize(patch-patch.mean(-1,keepdim=True),dim=-1,eps=.05)
    axis=b.new_tensor([[-1.,0.],[0.,-1.],[1.,0.],[0.,1.]])
    span=torch.linspace(-.41,.41,10,device=b.device);r=torch.linspace(-.21,.21,13,device=b.device)
    center=v[:,:,None]+.5*size[:,:,None]*axis
    step=axis*torch.maximum(size,b.new_tensor([12./640,12./360]))[:,:,None]
    along=axis.flip(-1)*size[:,:,None]
    grid=center[:,:,:,None,None]+step[:,:,:,None,None]*r[:,None,None]+along[:,:,:,None,None]*span[:,None]
    pix=sample(grid).view(B,N,4,13,10);diff=pix.diff(dim=3)
    edges=torch.cat((torch.log1p(diff.abs().mean(-1)*50),torch.asinh(diff.mean(-1)*40)),-1)
    return patch,edges
@torch.no_grad()
def prepare(ns,raw,device='cuda'):
    src=moved(raw,device);b=top(src['b'],src['idx']);z=top(src['l'],src['idx']);p=z.sigmoid()
    g=geo();im=np.load(GRAY,mmap_mode='r');parts=[];edge=[]
    for j in range(0,len(ns),32):
        sl=slice(j,j+32);gray=torch.from_numpy(im[[g['index'][n] for n in ns[sl]]]).to(device)[:,None].float()/255.
        t,u=physical(b[sl],gray);parts.append(t);edge.append(u)
    q=F.normalize(src['q'].float(),dim=-1);roi=F.normalize(src['roi'].float(),dim=-1)
    obs=torch.cat([torch.cat(edge),torch.log1p(60*src['edge'].float().flatten(3))],-1)
    sen=src['sen'].float().clamp(-6,6)
    f=dict(q=q,roi=roi,sen=sen,edge=obs,patch=torch.cat(parts),b=b,z=z,p=p,cls=F.normalize(p,dim=-1))
    assert all(t.shape[:2]==(len(ns),Q) and torch.isfinite(t).all() for t in f.values())
    return f
def project(box,H):
    # Project center and side midpoints in normalized image coordinates; avoid enclosing-box inflation.
    axis=box.new_tensor([[0.,0.],[-.5,0.],[0.,-.5],[.5,0.],[0.,.5]])
    x=box[...,None,:2]+axis*box[...,None,2:]
    y=F.pad(x,(0,1),value=1.)@H[...,None,:,:].transpose(-1,-2)
    y=y[...,:2]/y[...,2:].clamp_min(.1);wh=(y[...,3:5,:]-y[...,1:3,:]).norm(dim=-1)
    return torch.cat([y[...,0,:],wh],-1)
def objects(f,t):
    # B x (ref frame) x (current query) x (reference query), only 2 per frame survive.
    i=t['src'];j=t['ref'];B,R=j.shape;b=f['b'][i];ref=project(f['b'][j],t['H']);s=b[...,2:].clamp_min(.003)
    good=t['mask'][:,:,None]&(ref[...,:2]>-.1).all(-1)&(ref[...,:2]<1.1).all(-1)&(ref[...,2:]>1e-5).all(-1)&(ref[...,2:]<1.3).all(-1)
    def sim(k):return f[k][i,None]@f[k][j].transpose(-1,-2)
    sem,roi,cls,patch=map(sim,('q','roi','cls','patch'))
    src=b[:,None,:,None];dst=ref[:,:,None];a=corners(src);c=corners(dst)
    inter=(torch.minimum(a[...,2:],c[...,2:])-torch.maximum(a[...,:2],c[...,:2])).clamp_min(0).prod(-1)
    ov=inter/(src[...,2:].prod(-1)+dst[...,2:].prod(-1)-inter).clamp_min(1e-8)
    scale=(src[...,2:]+dst[...,2:])*.5+b.new_tensor([4./640,4./360]);dd=(dst[...,:2]-src[...,:2])/scale;dist=dd.norm(dim=-1)
    ds=(dst[...,2:].clamp_min(.003)/src[...,2:].clamp_min(.003)).log().abs().sum(-1)
    conf=f['p'][j].amax(-1)[:,:,None,:]
    merit=1.8*sem+1.2*roi+.45*patch+.35*cls+.30*conf+2*ov-.50*dist.clamp_max(4)-.36*ds
    merit=merit.masked_fill(~good[:,:,None],-1000.)
    best,k=merit.topk(2,dim=-1);rev=merit.max(2,keepdim=True).values
    def pick(x):return x.expand_as(merit).gather(-1,k)
    ri=(j[:,:,None,None]*Q+k);other=ref.flatten(0,2)[(torch.arange(B*R,device=b.device).view(B,R,1,1)*Q+k)]
    dr=(corners(other)-a)/s[:,None,:,None].repeat(1,1,1,1,2)
    dr=dr.clamp(-1,1);p=f['p'][i,None,:,None];y=f['p'].flatten(0,1)[ri]
    pt=t['pts'][...,None,:,:];dxy=(pt[...,:2]-b[:,None,:,None,:2])/(s[:,None,:,None]+b.new_tensor([.025,.035]))
    near=torch.exp(-2*dxy.square().sum(-1));density=near.sum(-1).log1p();prox=near.max(-1).values
    valid=(best>-100.)&(pick(dist)<3.5)&(pick(ds)<2.4)
    def expand(x):return x[...,None,None].expand_as(best)
    info=torch.stack([pick(sem),pick(roi),pick(cls),pick(patch),pick(ov),pick(dist).clamp_max(4),pick(ds).clamp_max(3),
        pick(rev-merit).clamp(0,3),best.clamp(-2,6)/5,expand(t['corr']),expand(t['inlier'].log()/6),expand(t['err']),
        density[...,None].expand_as(best),prox[...,None].expand_as(best),p.amax(-1).expand_as(best),y.amax(-1),
        (p.argmax(-1)==y.argmax(-1)).float(),y.gather(-1,p.argmax(-1,keepdim=True).expand_as(y[...,:1])).squeeze(-1),
        (y-p).abs().amax(-1),torch.arange(2,device=b.device,dtype=b.dtype).expand_as(best)],-1)
    pack=lambda x:x.transpose(1,2).flatten(2,3).contiguous()
    return dict(index=pack(ri),geom=pack(info),offset=pack(dr),valid=pack(valid))
@torch.no_grad()
def edges(tag,ns,query,f,negative=False):
    a=nominees(tag,ns,query,negative);device=f['b'].device;chunks=[]
    for j in range(0,len(query),24):
        x={k:torch.as_tensor(v[j:j+24],device=device) for k,v in a.items()};chunks.append(objects(f,x))
    d=cat(chunks);assert d['geom'].shape==(len(query),Q,6,20) and all(torch.isfinite(t).all() for t in d.values())
    assert not d['valid'][~torch.as_tensor(a['mask'].any(1),device=device)].any()
    event('graph',split=tag,n=len(query),negative=negative,images=int(d['valid'].any(2).any(1).sum()),links=int(d['valid'].sum()))
    return d
