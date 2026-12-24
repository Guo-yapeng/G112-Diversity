from calibrated58 import *
def calc(k):
    a=b.calc(ns,arms[k]);cs=b.classes(a);return dict(arm=k,**b.summary(a),common=np.mean([i['ap'] for i in cs if i['cls'] not in RARE])),[dict(arm=k,**i) for i in cs]
if __name__=='__main__':
    names,n,z,p,meta=data('Hard',True);ns=names[n:];t=token(z);m=train_model(names[:n],t,z,n);atomic(D/'dev_coefficients.npz',lambda h:np.savez(h,**m))
    for kind in ['Hard','Route']:
        with np.load(C/(kind+'_dev.npz')) as q:assert q['names'].tolist()==ns;arms=additions(q['p'],q['a'],q['s'],m)
        with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:rows,cs=zip(*pool.map(calc,arms))
        for row,q in zip(rows,cs):print(kind,row['arm'],*[round(row[k],4) for k in ['map','ap75','common']],np.round([u['ap']-v['ap'] for u,v in zip(q,cs[0])],2),flush=True)
        table(D/(kind+'_cal.csv'),rows);table(D/(kind+'_classes_cal.csv'),sum(cs,[]))
