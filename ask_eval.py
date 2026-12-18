"""All decision thresholds are selected on validation. No reference text in released metrics."""
from clarify_data import read,safe
import numpy as np,json,re
from pathlib import Path
from collections import Counter
from sklearn.metrics import precision_recall_curve,f1_score,precision_score,recall_score,average_precision_score,roc_auc_score,confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
def save(name,x):Path(name+'.json').write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
def norm(s):return re.sub('[^一-龥a-z0-9]','',s.lower())
def bigrams(s):
    t=norm(s)
    return Counter(zip(t,t[1:]))
def overlap(a,b):
    a,b=bigrams(a),bigrams(b)
    return 2*sum((a&b).values())/max(1,sum(a.values())+sum(b.values()))
def train_classic():
    d=read('clarify_train')
    for name in ['classic','last']:
        def text(t):return t.split('\n')[-1] if name=='last' else t
        v=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=2,sublinear_tf=True)
        X=v.fit_transform([text(x[0]) for x in d])
        clf=LogisticRegression(C=4,max_iter=500,random_state=42).fit(X,[bool(r[1]) for r in d])
        for split in ['val','test']:
            x=read('clarify_'+split)
            z=clf.decision_function(v.transform([text(t[0]) for t in x]))
            save('raw/'+name+'_'+split+'_eval',dict(scores=z.tolist()))
def perf(v,y,gold,p):
    prec,rec,t=precision_recall_curve(y,v)
    t=float(t[np.argmax((2*prec*rec/(prec+rec+1e-10))[:-1])])
    a=p>=t
    return dict(threshold=t,precision=precision_score(gold,a),recall=recall_score(gold,a),f1=f1_score(gold,a),
        ap=average_precision_score(gold,p),auc=roc_auc_score(gold,p),matrix=confusion_matrix(gold,a).tolist())
def compute():
    train=read('clarify_train');v=read('clarify_val');d=read('clarify_test')
    for a,b in [(train,d),(train,v),(v,d)]:
        assert not set(r[2] for r in a)&set(r[2] for r in b)
    y=np.array([bool(r[1]) for r in v]);g=np.array([bool(r[1]) for r in d])
    ref=[r[1] for r in d if r[1]]
    seen={norm(r[1]) for r in train if r[1]}
    info={'timing':{},'generation':{},'sessions':len(set(r[2] for r in d))}
    audit={'yval':y.astype(int).tolist(),'ytest':g.astype(int).tolist(),'scores':{},'overlap':{}}
    questions={'fixed':['请问您想办理什么，订单目前到了哪一步？']*len(ref)}
    for name,key,out in [('classic','scores','classic'),('last','scores','last'),('joint','scores','joint'),('joint','short','short'),('base','scores','base')]:
        a=read(name+'_val_eval');b=read(name+'_test_eval')
        p=np.array(b[key]);q=np.array(a[key])
        info['timing'][out]=perf(q,y,g,p)
        audit['scores'][out]=[q.tolist(),p.tolist()]
        if 'questions' in b:questions[out]=b['questions' if key=='scores' else 'short_questions']
    for name,outputs in questions.items():
        assert len(outputs)==len(ref)
        pairs=[overlap(x,r) for x,r in zip(outputs,ref)]
        audit['overlap'][name]=pairs
        info['generation'][name]=dict(overlap=float(np.mean(pairs)),distinct=len({norm(x) for x in outputs}),
             copied=sum(norm(x) in seen for x in outputs),form=sum(bool(re.fullmatch('[^?？\\n]{4,48}[？?]',x.strip())) and safe(x) for x in outputs))
    save('clarify_metrics',info);save('clarify_audit',audit)
    print(info)
if __name__=='__main__':
    import sys
    if 'classic' in sys.argv:train_classic()
    else:compute()

