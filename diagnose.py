"""Reproduce mechanism checks. Without raw data, use the saved lexical predictions."""
import json
import numpy as np
from pathlib import Path
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
def read(k):
    return json.loads(Path(k+'.json').read_bytes())
def dump(k,d):
    Path(k+'.json').write_text(json.dumps(d,indent=2))
def scores(key,split):
    r=read('results/'+key+'_'+split)
    return np.array([v['scores'] for v in r]),np.array([ord(v['gold'][0])-65 for v in r])
z,y=scores('sft','test')
i=np.arange(len(y))
def nll(z,y):
    return logsumexp(z,axis=1)-z[np.arange(len(y)),y]
if Path('raw/train_clean.json').exists():
    lex={}
    x,a,_=zip(*read('raw/train_clean'))
    t,b,_=zip(*read('raw/test_clean'))
    assert (b==y).all()
    for m in [1,2,3]:
        v=TfidfVectorizer(analyzer='char',ngram_range=(1,m))
        X=v.fit_transform(x);T=v.transform(t)
        p=LinearSVC(C=1,dual=True,random_state=42).fit(X,a).predict(T)
        lex[str(m)]=dict(dim=X.shape[1],correct=int(sum(p==y)),pred=p.tolist())
    lex['similarity']=(T@X.T).max(axis=1).toarray().ravel().tolist()
    assert lex['3']['pred']==read('svm')['test']['pred']
    dump('lexical',lex)
lex=read('lexical')
print([(k,lex[k]['correct'],lex[k]['dim']) for k in '123'])
sim=np.array(lex['similarity'])
groups=np.array_split(np.argsort(sim,kind='stable'),4)
_,k=np.unique([v['sid'] for v in read('results/sft_test')],return_inverse=True)
ix=np.random.default_rng(42).integers(0,k.max()+1,(10000,k.max()+1))
n=np.bincount(k)[ix].sum(1)
def diff(p,q):
    d=(p==y).astype(int)-(q==y).astype(int)
    ci=np.quantile(np.bincount(k,weights=d)[ix].sum(1)/n,[.025,.975])
    return [int(sum(d>0)),int(sum(d<0)),*list(ci*100)]
neg=z.copy()
neg[i,y]=-np.inf
hard=neg.argmax(1)
old=z[i,y]-z[i,hard]
pred={'svm':np.array(lex['3']['pred'])}
diag={}
for name in ['sft','continued','dpo','multi']:
    path=Path('results/'+name+'_test.json')
    if not path.exists():continue
    u,g=scores(name,'test')
    assert (g==y).all()
    v,b=scores(name,'val')
    temp=minimize_scalar(lambda t:nll(v/t,b).mean(),bounds=(.05,20),method='bounded').x
    p=pred[name]=u.argmax(1)
    m=u[i,y]-u[i,hard]
    wrong=p!=y
    assert (p==(u/temp).argmax(1)).all()
    diag[name]=dict(T=temp,nll=nll(u,y).mean(),cal=nll(u/temp,y).mean(),
        conf=softmax(u,axis=1).max(1)[wrong].mean(),correct=int(sum(~wrong)),
        covered=int(sum(softmax(u,axis=1).max(1)>=.9)),highwrong=int(sum(softmax(u,axis=1).max(1)[wrong]>=.9)),
        increased=int(sum(m>old)),increase_wrong=int(sum((m>old)&wrong)),
        switch=int(sum((m>0)&wrong)),pair=int(sum(m>0)),median=np.median(m),std=u.std(1).mean(),
        vs_sft=diff(p,z.argmax(1)))
    print(name,diag[name])
table=[dict(lo=sim[g].min(),hi=sim[g].max(),**{name:int(sum(p[g]==y[g])) for name,p in pred.items()}) for g in groups]
print(table)
contrasts={a+'-'+b:diff(pred[a],pred[b]) for a,b in [('multi','dpo'),('multi','continued'),('svm','dpo')] if a in pred}
print(contrasts)
dump('diagnostics',dict(models=diag,similarity=table,comparisons=contrasts))


