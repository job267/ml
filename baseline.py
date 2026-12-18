import json
from pathlib import Path
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score,confusion_matrix
def load(split):
    return list(zip(*json.loads(Path('raw/'+split+'_clean.json').read_bytes())))
x,y,_=load('train')
vec=TfidfVectorizer(analyzer='char',ngram_range=(1,3))
clf=LinearSVC(C=1,dual=True,random_state=42).fit(vec.fit_transform(x),y)
out={}
for split in ['val','test']:
    texts,gold,sids=load(split)
    pred=clf.predict(vec.transform(texts))
    out[split]=dict(accuracy=accuracy_score(gold,pred),macro_f1=f1_score(gold,pred,average='macro'),
       matrix=confusion_matrix(gold,pred).tolist(),pred=pred.tolist())
    print(split,out[split]['accuracy'],out[split]['macro_f1'])
Path('svm.json').write_text(json.dumps(out))
# A second, low-cost scale control with exactly the same 96 training rows.
import random
ids=random.Random(42).sample(range(len(x)),96)
vec=TfidfVectorizer(analyzer='char',ngram_range=(1,3))
clf=LinearSVC(C=1,dual=True,random_state=42).fit(vec.fit_transform([x[i] for i in ids]),[y[i] for i in ids])
pred=clf.predict(vec.transform(texts))
small=dict(accuracy=accuracy_score(gold,pred),macro_f1=f1_score(gold,pred,average='macro'),pred=pred.tolist())
print('small SVM',small['accuracy'],small['macro_f1'])
Path('svm96.json').write_text(json.dumps(small))
