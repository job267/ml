"""REINFORCE on simulated outcomes, one sampled route per visit."""
from routing import *
def learn(seed,x,b,e,h,c):
    rng=np.random.default_rng(seed)
    X=design(x,[x.mean(0),x.std(0)])
    B=design(b,[b.mean(0),b.std(0)])
    W=np.zeros((X.shape[1],3)); V=np.zeros((B.shape[1],3))
    baseline=.25
    for epoch in range(100):
        for j in rng.permutation(len(x)).reshape(-1,64):
            p=softmax(X[j]@W,axis=1)
            q=softmax(B[j]@V,axis=1)
            def draw(a):return (rng.random((len(a),1))>a.cumsum(1)[:,:2]).sum(1)
            first=draw(p);call=first==1
            last=draw(q)
            observed=cost(np.where(call,last,first),call,e[j],h,c)
            adv=(observed-baseline)[:,None]
            W-=.5*(X[j].T@((np.eye(3)[first]-p)*adv)/len(j)+.001*W)
            V-=.5*(B[j].T@((np.eye(3)[last]-q)*adv*call[:,None])/len(j)+.001*V)
            baseline=.9*baseline+.1*observed.mean()
    return dict(mx=[x.mean(0).tolist(),x.std(0).tolist()],mb=[b.mean(0).tolist(),b.std(0).tolist()],W=W.tolist(),V=V.tolist())
if __name__=='__main__':
    x,b,e=dataset('val','continued')
    X,B,E=dataset('test','continued')
    result={}
    for h in [.25,.5]:
        rows=[]
        for seed in range(20):
            m=learn(seed,x,b,e,h,.02)
            a,call=choose(X,B,m)
            if seed==0:save('sampled_'+str(h),m)
            rows.append([int(call.sum()),int(sum(a==2)),int(sum(cost(a,call,E,0,0))),float(cost(a,call,E,h,.02).mean())])
        result[str(h)]=rows
        print(h,np.mean(rows,0),np.std(rows,0,ddof=1),rows[0])
    save('sampled_metrics',result)

