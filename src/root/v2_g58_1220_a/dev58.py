from memory58 import *
def calc(k):
    a=b.calc(ns,arms[k]);cs=b.classes(a);return dict(arm=k,**b.summary(a),common=np.mean([i['ap'] for i in cs if i['cls'] not in RARE])),[dict(arm=k,**i) for i in cs]
if __name__=='__main__':
    names,n,z,p,meta=data('Hard',True);ns=names[n:];t=token(z);route=baseline('val',ns)[1]
    for kind,v in [('Hard',p),('Route',route)]:
        arms,a,s=evaluate(z,t,n,v,kind=='Route');print('ready',kind,flush=True);atomic(C/(kind+'_dev.npz'),lambda h:np.savez_compressed(h,names=ns,p=v,a=a,s=s))
        with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:rows,cs=zip(*pool.map(calc,arms))
        for row,q in zip(rows,cs):print(kind,row['arm'],*[round(row[k],4) for k in ['map','ap75','common']],np.round([u['ap']-v['ap'] for u,v in zip(q,cs[0])],2),flush=True)
        table(D/(kind+'_dev.csv'),rows);table(D/(kind+'_classes_dev.csv'),sum(cs,[]))
