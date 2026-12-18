from routing import *
_,k=np.unique([r['sid'] for r in load('results/continued_test')],return_inverse=True)
ix=np.random.default_rng(42).integers(0,k.max()+1,(10000,k.max()+1))
N=np.bincount(k)[ix].sum(1)
def ci(d):
    return np.quantile(np.bincount(k,weights=d)[ix].sum(1)/N,[.025,.975]).round(5).tolist()
r=load('routes')
out={}
for scene,g in r.items():
    expert,h,c=scene.split('_');h,c=float(h),float(c)
    x,b,e=dataset('test',expert)
    t={}
    for key,v in g.items():
        a=np.array(v['actions']);call=np.array(v['called']).astype(bool)
        assert not np.any((a==1)&~call)
        t[key]=cost(a,call,e,h,c)
        assert abs(t[key].mean()-v['loss'])<1e-10
    out[scene]={j:ci(t['policy']-t[j]) for j in ['review','cascade','logistic']}
    out[scene]['cascade_vs_svm']=ci(np.array(g['svm']['errors'])-g['cascade']['errors'])
    if scene in ('continued_0.5_0.02','continued_0.25_0.02'):
        print(scene,out[scene])
        a=np.array(g['policy']['actions']);calls=np.array(g['policy']['called'])
        print('after call',np.bincount(a[calls==1],minlength=3))
save('route_ci',out)
