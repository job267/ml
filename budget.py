import json,numpy as np
from scipy.special import softmax
from pathlib import Path
def read(k):return json.loads(Path(k+'.json').read_bytes())
a=read('adaptive_results');d=read('episodes')['test'];b=read('results/budgets')['test']
y=np.array(d['y']);u=np.array(d['hybrid0']);v=np.array(d['hybrid1']);t=a['temps']['hybrid0']
base=u.argmax(1);alt=(u+np.array(b['0'])+np.array(b['1'])).argmax(1)
idx=softmax(u/t,axis=1).max(1).argsort(kind='stable')
extra=np.array(b['len0'])+np.array(b['len1'])
rows=[]
for i in range(101):
    n=round(len(y)*i/100)
    p=base.copy();p[idx[:n]]=alt[idx[:n]]
    rows.append([n,int(sum(p==y)),int(sum(b['first'])+extra[idx[:n]].sum()),int(sum((p==y)&(base!=y))),int(sum((p!=y)&(base==y)))])
out=dict(rows=rows,full=[int(sum(v.argmax(1)==y)),int(sum(b['full']))],tokens={})
for scene,g in a['runs'].items():
    out['tokens'][scene]={k:int(np.dot(row['detail']['pre'],b['first'])+np.dot(row['detail']['post'],b['full'])) for k,row in g.items()}
print(rows[::25],out['full'])
print(out['tokens']['auto'])
Path('budget.json').write_text(json.dumps(out))

