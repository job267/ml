"""Paired session bootstrap on locked test predictions."""
from ask_eval import *
d=read('clarify_test')
info=json.loads(Path('clarify_metrics.json').read_bytes())
audit=json.loads(Path('clarify_audit.json').read_bytes())
g=np.array(audit['ytest'],bool)
_,idx=np.unique([r[2] for r in d],return_inverse=True)
audit['group']=idx.tolist()
save('clarify_audit',audit)
rng=np.random.default_rng(42);size=idx.max()+1
w=rng.multinomial(size,np.ones(size)/size,size=5000)
def count(x):return w@np.bincount(idx,weights=x,minlength=size)
results={}
for key in ['joint','short','base','classic','last']:
    p=np.array(audit['scores'][key][1])>=info['timing'][key]['threshold']
    f=2*count(p&g)/(count(p)+count(g))
    if key=='joint':base=f
    else:results['timing_'+key]=np.quantile(base-f,[.025,.975]).tolist()
for key in ['fixed','short','base']:
    a=np.zeros(len(g))
    a[g]=np.subtract(audit['overlap']['joint'],audit['overlap'][key])
    results['gen_'+key]=np.quantile(count(a)/count(g),[.025,.975]).tolist()
print(results)
save('clarify_intervals',results)
