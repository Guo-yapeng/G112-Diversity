"""G54: frozen DEIM queries + split-specific object memory; only model predictions as references."""
import sys,time,torch
from data54 import *
from measure54 import gt,read_pair
from features54 import t,source

SEEDS=(5301,5302,5303)
def provenance(tag):
    run=D/tag;rec=r.read(run/'features.json');check(rec['source']==source(tag),'feature identity')
    deps={p:digest(D/p) for p in ('protocol54.md','protocol_mem54.md','memory54.py','features54.py','data54.py','measure54.py')}
    manifest={path:sha for sha,path in (s.split(None,1) for s in (t.D/'manifest.sha256').read_text().splitlines())}
    check(all(manifest[str(t.D/key)]==value for key,value in t.SRC.items()) and digest(t.D/'warps.npz')==t.PIN,'wrong G53 core')
    check(digest(t.GRAY)=='88f81f0dbb309f8abc7c73831a7b02518ca9995900854e8a917faa85900780cc','grayscale source drift')
    check(t.MODES_USED=={'local':'graph','memory':'graph'} and t.SEEDS==SEEDS and t.BATCH==32 and t.EPOCHS=={'local':8,'memory':10},'unverified head configuration')
    return dict(source=rec['source'],features=rec['sha256'],tag=tag,geometry=t.PIN,negative=digest(t.G52/f'links_{tag}.csv'),deps=deps,g53=t.SRC,seeds=list(SEEDS))

def prepare(tag,pr):
    s=split(tag);tr,va=s['train'],s['val'];ns=tr+va;n=len(tr);src=C/tag/'features.pt';check(digest(src)==pr['features'],'feature SHA')
    ck=torch.load(src,map_location='cpu',weights_only=True);check(ck['names']==ns and ck['source']==pr['source'],'features roster')
    raw=ck['features'];info=t.prepare(ns,raw);it=torch.arange(n,device='cuda');iv=torch.arange(n,len(ns),device='cuda');mini={k:raw[k][n:].cuda() for k in ('l','b','idx')}
    base=t.base(mini['l'],mini['b']);ref=read_pair(tag,20)[1];np.testing.assert_allclose(base,ref,rtol=0,atol=1.3e-7)
    # Edges operate on the immutable ordering tr + va. Even padded indices point inside tr.
    def edges(query,idx,negative=False):
        links=t.edges(tag,ns,query,info,negative);j=links['index']//t.Q
        check(bool(((j>=0)&(j<n)&(j!=idx[:,None,None])).all()),'cross-gallery index');return links
    sel=np.flatnonzero(t.active(tag,tr));ids=torch.as_tensor(sel,device='cuda');links=edges([tr[i] for i in sel],it[ids]);check(len(ids)>32,'unusable train memory')
    # Materialize an isolated training bank. No held-out tensor or supervision in either fit call.
    train={k:x[:n].clone() for k,x in info.items()};supervision=t.supervision(dict(logits=train['z'].cpu(),box=train['b'].cpu()),[gt(x,'v2') for x in tr])
    d=dict(name='G54-'+tag,info=train,it=it,y=t.moved(supervision,'cuda'),sel=ids,e=links)
    test=dict(name='G54-'+tag,tag=tag,ns=ns,train=tr,val=va,iv=iv,info=info,raw=mini)
    return d,test,base,edges

def learn(d,seed,pr):
    run=D/pr['tag'];file=run/f'heads_{seed}.pt';info=run/f'heads_{seed}.json';identity=r.identity(pr)
    if not info.exists():
        local,l=t.fit(d,'local',seed);bank=t.embed(local,d);check(all(not z.requires_grad for z in bank.values()),'unfrozen local branch')
        direct_bank=dict(bank,dl=torch.zeros_like(bank['dl']),ds=torch.zeros_like(bank['ds']))
        direct,m=t.fit(d,'memory',seed+100,direct_bank);paired,u=t.fit(d,'memory',seed+100,bank)
        weights={name:net.state_dict() for name,net in [('local',local),('direct',direct),('paired',paired)]}
        r.write_atomic(file,lambda f:torch.save(dict(identity=identity,seed=seed,weights=weights),f))
        r.dump(info,dict(seed=seed,identity=identity,sha256=digest(file),local=l,direct=m,paired=u))
    rec=r.read(info);check(rec['identity']==identity and rec['sha256']==digest(file),'head identity')
    state=torch.load(file,map_location='cpu',weights_only=True);check(state['identity']==identity and state['seed']==seed,'head split/seed')
    nets=[]
    for name,cls in [('local',t.Local),('direct',t.Memory),('paired',t.Memory)]:
        net=cls();net.load_state_dict(state['weights'][name],strict=True);net.eval().cuda();nets.append(net)
        if 'weights' in locals():check(all(torch.equal(v,weights[name][k]) for k,v in net.state_dict().items()),'head replay')
    return nets

@torch.no_grad()
def loc_only(mini,ds,base):
    box=mini['b'];idx=mini['idx'];row=torch.arange(len(idx),device=idx.device)[:,None];b=box[row,idx];v=t.boxes(b,ds)
    def good(u):return ((u[...,:2]+u[...,2:]/2).clamp(0,1)>(u[...,:2]-u[...,2:]/2).clamp(0,1)).all(-1,keepdim=True)
    out=box.clone();out[row,idx]=torch.where(good(b)&good(v),v,b);p=t.base(mini['l'],out)
    check(np.array_equal(p[:,:,[0,5]],base[:,:,[0,5]]),'location arm re-ranked');return p

def mean(parts):return {k:{u:torch.stack([z[k][u] for z in parts]).double().mean(0).float() for u in x} for k,x in parts[0].items()}

@torch.no_grad()
def predict(models,data,base,build):
    graphs={'matched':build(data['val'],data['iv'])};graphs['prior']=graphs['matched'];graphs['random']=build(data['val'],data['iv'],True)
    res={'base':base};direct=[];conditional=[];mini=data['raw']
    for seed,(lh,dh,ch) in zip(SEEDS,models,strict=True):
        x=t.predict(data,(lh,dh),graphs);direct.append(x);conditional.append(t.predict(data,(lh,ch),{k:graphs[k] for k in ['matched','prior']}))
        res['direct_loc_'+str(seed)]=loc_only(mini,x['matched']['ds'],base)
    dr,pa=mean(direct),mean(conditional);dp=t.convert(data,dr,False);pp=t.convert(data,pa,False)
    check(np.array_equal(dp['base'],base) and np.array_equal(pp['base'],base),'base moved')
    for key,arm in [('matched','direct_loc'),('random','random_loc'),('prior','prior_loc')]:res[arm]=loc_only(mini,dr[key]['ds'],base)
    res.update(direct_class=dp['cross_class'],direct_both=dp['cross'],paired_loc=loc_only(mini,pa['matched']['ds'],base),local=pp['local'],joint=pp['matched'],with_loc=pp['loc'],with_class=pp['class'])
    mask=t.active(data['tag'],data['val']);valid=graphs['matched']['valid'].any(2).any(1).cpu().numpy();check(not valid[~mask].any(),'unexpected links')
    for name,p in res.items():
        check(np.isfinite(p).all() and p.shape==(667,100,6) and (np.diff(p[...,5],axis=1)<=0).all(),'invalid '+name)
        ref='local' if name in ('local','joint','with_loc','with_class') else 'base';check(np.array_equal(p[~mask],res[ref][~mask]),'unmatched changed: '+name)
    check(np.array_equal(res['direct_loc'][~valid],base[~valid]),'unusable links changed boxes')
    return res,dict(retrieved=int(mask.sum()),valid=int(valid.sum()),changed=int((abs(res['direct_loc']-base).max((1,2))>1e-7).sum()))

def main(tag):
    start=time.monotonic();run=D/tag;output=C/tag/'memory.npz';receipt=run/'memory_eval.json';pr=provenance(tag)
    if receipt.exists():
        q=r.read(receipt);check(q['plan']==pr and q['sha256']==digest(output),'incompatible memory result');return
    lock=acquire();space();r.environment(5301);torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=True
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        d,held,base,build=prepare(tag,pr);models=[learn(d,seed,pr) for seed in SEEDS];del d
        res,counts=predict(models,held,base,build);torch.cuda.synchronize()
    r.write_atomic(output,lambda f:np.savez(f,names=held['val'],**res))
    with np.load(output) as saved:check(saved['names'].tolist()==held['val'] and all(np.array_equal(p,saved[k]) for k,p in res.items()),'prediction replay')
    r.dump(receipt,dict(plan=pr,arms=list(res),sha256=digest(output),support=counts,seconds=time.monotonic()-start));print('memory frozen',tag,counts,flush=True)

if __name__=='__main__':main(sys.argv[1])
