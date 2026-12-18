import json,numpy as np
from pathlib import Path
from sklearn.metrics import f1_score,confusion_matrix,log_loss
from scipy.special import softmax
def read(p):return json.loads(Path(p+'.json').read_bytes())
def code(v):return ord(v[0])-65
rows=read('results/original_test')
y=np.array([code(r['gold']) for r in rows])
sessions,k=np.unique([r['sid'] for r in rows],return_inverse=True)
assert len(y)==428 and len(sessions)==347
svm=read('svm')
pred={'svm':np.array(svm['test']['pred'])}
stats={'svm':dict(val=svm['val']['accuracy'])}
for group,name,label in [('results','original','original'),('small','sft','small'),('results','sft','sft'),('results','continued','continued'),('results','dpo','dpo')]:
    r=read(group+'/'+name+'_test')
    assert all((a['gold'],a['sid'])==(b['gold'],b['sid']) for a,b in zip(rows,r))
    z=np.array([a['scores'] for a in r])
    pred[label]=z.argmax(1)
    v,t=read(group+'/metrics')[name]
    nll=log_loss(y,softmax(z,axis=1))
    assert abs(t['nll']-nll)<1e-4 and abs(t['macro_f1']-f1_score(y,pred[label],average='macro'))<1e-5
    stats[label]=dict(val=v['accuracy'],nll=nll,raw=t['raw_correct'])
for key,p in pred.items():
    stats[key].update(correct=int(sum(p==y)),acc=float(np.mean(p==y)),f1=f1_score(y,p,average='macro'),matrix=confusion_matrix(y,p).tolist())
    print(key,{a:round(b,4) for a,b in stats[key].items() if a!='matrix'})
idx=np.random.default_rng(42).integers(0,len(sessions),(10000,len(sessions)))
n=np.bincount(k)[idx].sum(1)
diff={}
for a,b in [('sft','small'),('continued','sft'),('dpo','continued'),('dpo','svm'),('continued','svm'),('sft','svm')]:
    delta=(pred[a]==y).astype(int)-(pred[b]==y).astype(int)
    samples=np.bincount(k,weights=delta)[idx].sum(1)/n
    diff[a+'-'+b]=[int(sum(delta>0)),int(sum(delta<0)),*list(100*np.quantile(samples,[.025,.975]))]
print(diff)
Path('analysis.json').write_text(json.dumps(dict(stats=stats,diff=diff),indent=2))

# Length bins are exploratory and contain no source strings.
lengths_path=Path('lengths.json')
if Path('raw/test_clean.json').exists():
    lengths_path.write_text(json.dumps([len(x[0]) for x in read('raw/test_clean')]))
lengths=np.array(read('lengths'))
groups={}
for low,high in [(5,10),(11,30),(31,96)]:
    mask=(lengths>=low)&(lengths<=high)
    groups[str(low)]=dict(n=int(mask.sum()),**{a:int(sum(p[mask]==y[mask])) for a,p in pred.items()})
print(groups)
Path('groups.json').write_text(json.dumps(groups,indent=2))
