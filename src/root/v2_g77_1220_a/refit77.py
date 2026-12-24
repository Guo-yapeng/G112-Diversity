from network77 import *
def check():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    for line in (D/'frozen.sha256').read_text().splitlines():
        h,path=line.split('  ');assert sha(D/path)==h,path
    d=Path(os.environ['G71']);assert (D/'fitdata77.py').read_text()==(d/'fitdata71.py').read_text().replace("['G71']","['G77']").replace("['CACHE71']","['CACHE77']").replace('fitdata71.py','fitdata77.py');assert (D/'network77.py').read_text()==(d/'network71.py').read_text().replace('from fitdata71','from fitdata77').replace('network71.py','network77.py')
def run():
    check();tag='TestFull';s,p,q,ema=l.get_bank(tag);assert len(p)==2000 and len(q)==1000 and len(set(s['train'])&set(s['val']))==0;targets=l.init(s,p);ss=train_roster(tag,s);assert set(ss['refs'])==set(s['train'])==set(f.ns[:2000])
    assert all(n!=r and r in l.mem for n,rs in ss['refs'].items() for r,_,_ in rs);assert not any(n in l.mem for n in s['val'])
    train,key=fitdata(tag,s,p,ema);nets,model=fit(tag,p,train,key);assert all(torch.isfinite(u).all() for net in nets for u in net.parameters());dump(D/'fit.json',dict(model=model,ema=ema,targets=targets,train=len(p),heads=len(nets),test_labels=False,query_self_excluded=True));print('complete',tag,len(nets),flush=True)
if __name__=='__main__':run()
