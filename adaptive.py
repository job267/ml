"""Adaptive selective classification. Replay with no access to future states in decision features."""
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize_scalar
from sklearn.model_selection import GroupShuffleSplit
def load(k):return json.loads(Path(k+'.json').read_bytes())
def save(k,d):Path(k+'.json').write_text(json.dumps(d,ensure_ascii=False),encoding='utf8')
# Network of possible observations. 0=SVM,1=Qwen,2=ask,3=manual.
A=[[0,1,2,3],[0,1,2,3],[0,1,3],[0,1,3]]
scenarios={'normal':[.02,.06,.35],'busy':[.02,.06,.65],'cheap':[.02,.01,.35],'gpu':[.15,.06,.35],'auto':[.02,.06,1.2]}
def features(p):
    a=np.sort(p,axis=1)
    return np.c_[a[:,-1],a[:,-1]-a[:,-2]]
def states(s,q):
    a=features(s);b=features(q)
    return a,np.c_[a,b,s.argmax(1)==q.argmax(1)]
def setup(d,T,model='hybrid'):
    y=np.array(d['y']);X=[];E=[];P=[]
    for i in '01':
        ps,pq=[softmax(np.array(d[k+i])/T[k+i],axis=1) for k in ('svm',model)]
        X.extend(states(ps,pq));P.extend([ps,pq])
        E.append(np.c_[ps.argmax(1)!=y,pq.argmax(1)!=y])
    return X,np.array(E,dtype=float),P
def forward(X,E,W,cost,mode='rl',rng=None):
    n=len(X[0]);q,a,h=cost;L=np.arange(n)
    acts=[];probs=[]
    for j,x in enumerate(X):
        p=softmax(x@W[j],axis=1)
        probs.append(p)
        u=p.argmax(1) if rng is None else (rng.random((n,1))>p.cumsum(1)[:,:-1]).sum(1)
        acts.append(np.array(A[j])[u])
    if mode in ['svm','qwen','ask','askq','all','rule']:
        acts[0][:]={'svm':0,'qwen':1,'ask':2,'askq':2,'all':1,'rule':0}[mode]
        acts[1][:]=2 if mode=='all' else 1
        acts[2][:]=1 if mode in ['askq','all'] else 0
        acts[3][:]=1
    q0=acts[0]==1
    first=np.where(q0,acts[1],acts[0])
    ask=first==2
    q1=ask&(acts[2]==1)
    last=np.where(ask,np.where(q1,acts[3],acts[2]),first)
    hand=last==3
    wrong=E[ask.astype(int),L,np.minimum(last,1)]*(~hand)
    loss=wrong+h*hand+a*ask+q*(q0.astype(int)+q1)
    return acts,probs,[np.ones(n,bool),q0,ask,q1],dict(loss=loss,wrong=wrong,human=hand,ask=ask,calls=q0.astype(int)+q1,pre=q0,post=q1,last=last)
def norm(x,par):return np.c_[np.ones(len(x)),(x-par[0])/par[1]]
def train(X,E,cost,seed,ban=None):
    rng=np.random.default_rng(seed)
    W=[np.zeros((x.shape[1],len(A[j]))) for j,x in enumerate(X)]
    locks=[[] for _ in W]
    for j,w in enumerate(W):
        for k,v in enumerate(A[j]):
            if (v==3 and cost[2]>1) or (ban=='ask' and v==2) or (ban=='q' and j%2==0 and v==1):
                w[0,k]=-100;locks[j].append(k)
    base=.35;curve=[]
    for ep in range(100):
        losses=[]
        for ix in np.array_split(rng.permutation(len(X[0])),5):
            x=[t[ix] for t in X]
            acts,pr,m,out=forward(x,E[:,ix],W,cost,rng=rng)
            advantage=out['loss']-base
            base=.9*base+.1*out['loss'].mean()
            losses.append(out['loss'].mean())
            for j,w in enumerate(W):
                grad=x[j].T@(((acts[j][:,None]==A[j])-pr[j])*(m[j]*advantage)[:,None])/len(ix)
                w-=.65*(grad+.001*w)
                w[0,locks[j]]=-100
        curve.append(float(np.mean(losses)))
    return W,curve
def summary(t):
    N=len(t['loss']);v={k:int(a.sum()) for k,a in t.items() if k not in ('last','loss')}
    v['cost']=float(t['loss'].mean());v['acc']=1-v['wrong']/max(1,N-v['human'])
    return v
def main():
    data=load('episodes');v=data['val'];d=data['test']
    cal,idx=next(GroupShuffleSplit(n_splits=1,test_size=.65,random_state=42).split(v['y'],groups=v['sid']))
    T={};metrics={}
    for k in ['svm','continued','dpo','hybrid']:
        for i in '01':
            name=k+i;b=np.array(v[name])[cal];y=np.array(v['y'])[cal]
            def nll(z,g):return float((logsumexp(z,1)-z[np.arange(len(g)),g]).mean())
            t=minimize_scalar(lambda t:nll(b/t,y),bounds=(.025,20),method='bounded').x
            T[name]=t
            z=np.array(d[name]);g=np.array(d['y']);p=softmax(z/t,axis=1);err=p.argmax(1)!=g
            metrics[name]=dict(T=t,nll=nll(z,g),cal=nll(z/t,g),correct=int(sum(~err)),
              high=int(sum(err&(softmax(z,axis=1).max(1)>=.9))),after=int(sum(err&(p.max(1)>=.9))),
              brier=float(np.sum((p-np.eye(8)[g])**2,axis=1).mean()))
    X,e,_=setup(v,T);Z,E,P=setup(d,T)
    pars=[[x[idx].mean(0).tolist(),np.maximum(x[idx].std(0),.01).tolist()] for x in X]
    X=[norm(x[idx],m) for x,m in zip(X,pars)];e=e[:,idx]
    Z=[norm(x,m) for x,m in zip(Z,pars)]
    rawx,_,_=setup(v,{k:1 for k in T}); rawz,_,_=setup(d,{k:1 for k in T})
    rawpars=[[x[idx].mean(0).tolist(),np.maximum(x[idx].std(0),.01).tolist()] for x in rawx]
    rawx=[norm(x[idx],m) for x,m in zip(rawx,rawpars)]
    rawz=[norm(x,m) for x,m in zip(rawz,rawpars)]
    out=dict(rawpar=rawpars,temps=T,metrics=metrics,cal=len(cal),policy=len(idx),par=pars,runs={})
    print('split',len(cal),len(idx));print(metrics)
    for name,c in scenarios.items():
        rows={};out['runs'][name]=rows
        for mode in ['svm','qwen','ask','askq','rl','noAsk','noQ','raw']:
            stats=[]
            for seed in range(10 if mode in ['rl','noAsk','noQ','raw'] else 1):
                if mode in ['rl','noAsk','noQ','raw']:
                    W,curve=train(rawx if mode=='raw' else X,e,c,seed,{'noAsk':'ask','noQ':'q'}.get(mode))
                else:W=[np.zeros((x.shape[1],len(A[j]))) for j,x in enumerate(X)];curve=[]
                t=forward(rawz if mode=='raw' else Z,E,W,c,mode)[-1]
                stats.append(summary(t))
                if seed==0:
                    rows[mode]=dict(stats=stats,W=[w.tolist() for w in W],curve=curve,detail={k:a.tolist() for k,a in t.items()})
            print(name,mode,stats[0],np.mean([m['cost'] for m in stats]),flush=True)
        # Simple threshold cascade. Enumerate confidence cutoffs on policy data.
        def rule(z,err,cut):
            pa,pq,ph=cut
            conf=[u[:,1]*m[1][0]+m[0][0] for u,m in zip(z,pars)]
            ask=conf[0]<pa
            call=np.where(ask,conf[2],conf[0])<pq
            hand=np.where(ask,np.where(call,conf[3],conf[2]),np.where(call,conf[1],conf[0]))<ph
            wrong=err[ask.astype(int),np.arange(len(ask)),call.astype(int)]*(~hand)
            return dict(ask=ask,human=hand,pre=call&~ask,post=call&ask,calls=call.astype(int),wrong=wrong,
                        last=np.where(hand,3,call.astype(int)),loss=wrong+c[0]*call+c[1]*ask+c[2]*hand)
        from itertools import product
        grid=[0,.4,.55,.7,.8,.9,.95,1.01]
        cut=min(product(grid,grid,grid if c[2]<1 else [0]),key=lambda a:rule(X,e,a)['loss'].mean())
        t=rule(Z,E,cut)
        rows['rule']=dict(cut=cut,stats=[summary(t)],detail={k:a.tolist() for k,a in t.items()})
        print('rule',cut,summary(t))
        save('adaptive_results',out)
if __name__=='__main__':main()
