from zoom83 import *
import zoom83 as z
def fit(tag):
    lock=start();plan=check();tr,va,path,initial=roster(tag);dest=D/tag;dest.mkdir(exist_ok=True);file=dest/'ema7.pt';note=dest/'fit.json';config=dict(tag=tag,train=identity(tr),holdout=identity(va),source=initial,plan=plan,params=LR,seed=SEED,steps=math.ceil(len(tr)/16),micro=MICRO,epochs=EPOCHS,shape=[H,B]);assert min(space())>1.35
    if note.exists():
        rec=read(note);assert rec['plan']==config and sha(file)==rec['sha'];print('verified prior',tag);return
    assert not file.exists();until(3000);tic=time.monotonic();event('setup',config=config);z.bank=a.load(tr);h=hashlib.sha256()
    for n,(_,y,dig) in z.bank.items():np.testing.assert_array_equal(y,gt(n,'v2'));h.update((n+' '+','.join(dig)+'\n').encode())
    assert set(z.bank)==set(tr) and not set(va)&set(z.bank);steps=config['steps'];log=[];state=build(path);net,ema,loss,opt=state
    with ThreadPoolExecutor(6) as pool:
        for epoch in range(1,EPOCHS+1):
            start0=time.monotonic();g.p.trainmode(net);r.seed_all(SEED+epoch);order=list(np.random.default_rng([SEED,epoch]).permutation(tr));order+=order[:steps*16-len(order)];assert set(order)==set(tr) and len(order)==steps*16;epoch_hist=[];torch.cuda.reset_peak_memory_stats()
            def submit(i):return [pool.submit(sample,(order[j],epoch,j)) for j in range(i*16,i*16+16)]
            queue=[submit(i) for i in range(2)]
            for i in range(steps):
                until();rows=queue.pop(0)
                if i+2<steps:queue.append(submit(i+2))
                batch=[u.result() for u in rows];stat=update(state,batch,(epoch-1)*steps+i+1,steps,epoch);assert np.isfinite(stat).all();epoch_hist.append(stat);del batch,rows
                if i in (0,3,9,19,39,59,79,99,119,steps-1):event('train',tag=tag,epoch=epoch,step=i+1,of=steps,seconds=round(time.monotonic()-start0,1),peak=round(torch.cuda.max_memory_allocated()/2**30,2),values=np.mean(epoch_hist,0).round(5).tolist())
            row=dict(epoch=epoch,steps=steps,stats=np.mean(epoch_hist,0).tolist(),seconds=round(time.monotonic()-start0,1),seq=identity(list(map(str,order))));log.append(row);dump(dest/f'epoch{epoch}.json',row);event('epoch',**row)
    check();assert all(torch.isfinite(q).all() for q in ema.parameters());atomic(file,lambda fd:torch.save(dict(ema=ema.cpu().state_dict(),plan=config),fd));obj=torch.load(file,map_location='cpu',weights_only=True);assert obj['plan']==config and all(torch.equal(t,obj['ema'][k]) for k,t in ema.state_dict().items());rec=dict(plan=config,images=h.hexdigest(),history=log,sha=sha(file),seconds=round(time.monotonic()-tic,1));dump(note,rec);event('verified',tag=tag,sha=rec['sha'],seconds=rec['seconds'])
if __name__=='__main__':fit(sys.argv[1])
