"""Two-stage routing on frozen experts. Costs are simulation units."""
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

def load(name):return json.loads(Path(name+'.json').read_bytes())
def save(name,x):Path(name+'.json').write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
def fit_svm():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    import joblib
    texts,y,_=zip(*load('raw/train_clean'))
    v=TfidfVectorizer(analyzer='char',ngram_range=(1,3))
    clf=LinearSVC(C=1,dual=True,random_state=42).fit(v.fit_transform(texts),y)
    joblib.dump((v,clf),'raw/local_svm.joblib')
    out={}
    for split in ('val','test'):
        x,g,sid=zip(*load('raw/'+split+'_clean'))
        z=clf.decision_function(v.transform(x))
        assert z.argmax(1).tolist()==load('svm')[split]['pred']
        assert list(sid)==[r['sid'] for r in load('results/continued_'+split)]
        out[split]=z.tolist()
    save('svm_scores',out)

def feat(z):
    a=np.sort(z,axis=1)
    return np.c_[a[:,-1],a[:,-1]-a[:,-2]]
def features(z,u):
    x=feat(z)
    return x,np.c_[x,feat(u),z.argmax(1)==u.argmax(1)]
def dataset(split,expert):
    rows=load('results/'+expert+'_'+split)
    z=np.array(load('svm_scores')[split])
    u=np.array([r['scores'] for r in rows])
    g=np.array([ord(r['gold'][0])-65 for r in rows])
    return (*features(z,u),np.c_[z.argmax(1)!=g,u.argmax(1)!=g].astype(float))

def design(x,m):
    return np.c_[np.ones(len(x)),(x-m[0])/m[1]]
def policy(x,b,e,h,c):
    # Exact gradient through both policy stages. No label features.
    mx=[x.mean(0).tolist(),x.std(0).tolist()]
    mb=[b.mean(0).tolist(),b.std(0).tolist()]
    X,B=design(x,mx),design(b,mb)
    K=X.shape[1]*3
    def obj(w):
        P=softmax(X@w[:K].reshape(-1,3),axis=1)
        Q=softmax(B@w[K:].reshape(-1,3),axis=1)
        post=np.c_[e,np.full(len(e),h)]
        future=(Q*post).sum(1)
        pre=np.c_[e[:,0],future+c,np.full(len(e),h)]
        value=(P*pre).sum(1)
        da=X.T@(P*(pre-value[:,None]))
        db=B.T@((Q*(post-future[:,None]))*P[:,1,None])
        return value.mean()+.0005*w@w,np.r_[da.ravel(),db.ravel()]/len(X)+.001*w
    res=minimize(obj,np.zeros(K+B.shape[1]*3),jac=True,method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-8})
    assert res.success
    return dict(mx=mx,mb=mb,W=res.x[:K].reshape(-1,3).tolist(),V=res.x[K:].reshape(-1,3).tolist())
def choose(x,b,model):
    pre=(design(x,model['mx'])@model['W']).argmax(1)
    call=pre==1
    post=(design(b,model['mb'])@model['V']).argmax(1)
    return np.where(call,post,pre),call
def cost(a,call,e,h,c):
    return np.where(a==2,h,e[np.arange(len(a)),np.minimum(a,1)])+call*c
def run(expert,h,c,save_model=False):
    x,b,e=dataset('val',expert)
    X,B,E=dataset('test',expert)
    n=len(E)
    arms={}
    def add(name,a,call):
        a=np.broadcast_to(a,(n,));call=np.broadcast_to(call,(n,))
        wrong=cost(a,call,E,0,0)
        loss=cost(a,call,E,h,c)
        auto=int(sum(a!=2))
        arms[name]=dict(calls=int(sum(call)),reviews=n-auto,wrong=int(sum(wrong)),
            accuracy=1-sum(wrong)/auto if auto else None,loss=float(loss.mean()),
            actions=a.tolist(),called=call.astype(int).tolist(),errors=wrong.astype(int).tolist())
    add('svm',0,False);add('qwen',1,True)
    # Validation-selected thresholds: abstain or forward when SVM margin is small.
    for label,target in [('review',2),('cascade',1)]:
        def risk(t):
            a=np.where(x[:,1]<t,target,0)
            return cost(a,a==1,e,h,c).mean()
        t=min([0,*sorted(x[:,1]),1e6],key=risk)
        a=np.where(X[:,1]<t,target,0)
        add(label,a,a==1)
        arms[label]['threshold']=t
    # Estimate each expert's risk before calling it. Only SVM features available.
    prob=np.stack([LogisticRegression().fit(x,g).predict_proba(X)[:,1] for g in e.T],axis=1)
    a=np.c_[prob[:,0],prob[:,1]+c,np.full(n,h)].argmin(1)
    add('logistic',a,a==1)
    m=policy(x,b,e,h,c)
    add('policy',*choose(X,B,m))
    if save_model or h==.5:save('router_'+expert+('_busy' if h==.5 else ''),dict(**m,h=h,c=c,expert=expert))
    return arms

if __name__=='__main__':
    if Path('raw/train_clean.json').exists():fit_svm()
    allruns={}
    for expert in ['continued','dpo']:
        for h,c in [(.25,.02),(.1,.02),(.5,.02),(.25,0),(.25,.10)]:
            main=h==.25 and c==.02
            a=run(expert,h,c,main)
            allruns[f'{expert}_{h}_{c}']=a
            print(expert,h,c)
            for key,v in a.items():
                if main or key in ['review','policy']:
                    print(key,v['calls'],v['reviews'],v['wrong'],round(v['accuracy'] or 0,4),round(v['loss'],4))
    save('routes',allruns)


