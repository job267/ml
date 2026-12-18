"""Build session-held-out entropy observations. Only text-free arrays are exported."""
import numpy as np,json,re,hashlib
from pathlib import Path
from scipy.special import softmax
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from clarify_data import label
from prepare import clean,read,names
def dump(k,d):Path(k+'.json').write_text(json.dumps(d,ensure_ascii=False),encoding='utf8')
def build():
    logs={};examples={}
    for split in ['train','val','test']:
        triples=[];first={}
        for r in read(split):
            if r['QRole']!='用户':continue
            sid=hashlib.sha256(str(r['Session_id']).encode()).hexdigest()[:16]
            ts=r['Dialogue']
            for a in r['QA']:
                if a['intent'] not in names:continue
                y=names.index(a['intent'])
                ids=sorted(set(int(i) for i in a['QueSummUttIDs'] if ts[int(i)]['speaker']=='Q'))
                if not ids:continue
                parts=[ts[i]['utterance'] for i in ids]
                first.setdefault((clean('。'.join(parts)),y,sid),clean(parts[0]))
                for n,(i,j) in enumerate(zip(ids,ids[1:])):
                    mids=[clean(t['utterance']) for t in ts[i+1:j] if t['speaker']=='A']
                    q=label(mids)
                    if q:
                        u=clean('。'.join(parts[:n+1]));v=clean(ts[j]['utterance'])
                        triples.append([u,clean(u+'。'+v),y,sid,q])
        logs[split]=triples
        examples[split]=[[first[(x,y,sid)],x,y,sid] for x,y,sid in read(split+'_clean')]
        print(split,len(triples),sum(x[0]!=x[1] for x in examples[split]))
    train=examples['train']
    groups=np.array([r[3] for r in train])
    for mode,rows in [('episodes',examples),('observed',logs)]:
        out={}
        for split,entries in rows.items():
            z=np.zeros((len(entries),2,8))
            # For held-out tests, reuse the fixed classifier. For training only, cross-fit.
            if split=='train':
                folds=GroupKFold(5).split(train,groups=groups)
            else:folds=[(range(len(train)),[])]
            for it,iv in folds:
                excluded=set(groups[list(iv)])
                ix=[i for i,r in enumerate(entries) if split!='train' or r[3] in excluded]
                if split=='train':ix=[i for i in ix if entries[i][3] in excluded]
                vec=TfidfVectorizer(analyzer='char',ngram_range=(1,3))
                fit=[train[i] for i in it]
                clf=LinearSVC(C=1,dual=True,random_state=42).fit(vec.fit_transform([r[1] for r in fit]),[r[2] for r in fit])
                for j in [0,1]:
                    z[ix,j]=clf.decision_function(vec.transform([entries[i][j] for i in ix]))
            keep=np.where(np.max(np.abs(z),axis=(1,2))>0)[0]
            part=[entries[i] for i in keep]
            dump('raw/ig_'+mode+'_'+split,part)
            out[split]=dict(pre=softmax(z[keep,0]/.38776496136713695,axis=1).tolist(),post=softmax(z[keep,1]/.38776496136713695,axis=1).tolist(),y=[r[2] for r in part],sid=[r[3] for r in part],extra=[r[0]!=r[1] for r in part])
        dump('ig_'+mode,out)
if __name__=='__main__':build()
