from ig_reward import *
from sklearn.metrics import roc_auc_score
def auc(x):
    a,b=x['matched'],x['shuffled']
    return roc_auc_score([1]*len(a)+[0]*len(b),a+b)
def summarize(d,i):
    h,b,c=gains(d,i)
    y=np.array(d['y'])[i];p=np.array(d['pre'])[i]
    return dict(n=len(y),prior=float((p.argmax(1)==y).mean()),h=h.mean(),b=b.mean(),up=int(sum(c>0)),down=int(sum(c<0)),drop=int(sum(h>0)),worse=int(sum((h>0)&(b<0))))
def run():
    ev=read('ig_eval');d=read('ig_episodes')['test'];s=read('ig_observed')['test']
    i=ev['idx'];assert i==np.flatnonzero(d['extra']).tolist()
    h,b,c=gains(d,i);base=summarize(d,i)
    _,k=np.unique(np.array(d['sid'])[i],return_inverse=True)
    ix=np.random.default_rng(72).integers(0,k.max()+1,(5000,k.max()+1))
    def ci(x):return np.quantile(np.bincount(k,weights=x)[ix].sum(1)/np.bincount(k)[ix].sum(1),[.025,.975]).tolist()
    center=read('ig_reward')['center']
    def chance(v,diff=0):return gate(v['scores'],center+diff)*v['ok']
    ref=ev['models']['clarify'];rows={}
    for name,v in ev['models'].items():
        p=chance(v);z=p-chance(ref)
        rows[name]=dict(flat=base['prior']+(.5*np.array(v['ok'])*c).mean(),duplicate=np.mean(v['dup']),valid=np.mean(v['ok']),unique=v['unique'],changed=v['changed'],prob=p.mean(),h=(p*h).mean(),b=(p*b).mean(),acc=base['prior']+(p*c).mean(),dh_ci=ci(z*h),acc_ci=ci(z*c),db_ci=ci(z*b),sensitivity=[float(((chance(v,t)-chance(ref,t))*c).mean()) for t in [-1,0,1]],guard=np.where(v['ok'],p*(.1*h+.5*b+.3*c)-.04-.08*np.array(v['dup']),-.65).mean())
    out=dict(history=summarize(s,slice(None)),base=base,train_auc=auc(read('ig_sim')),test_auc=auc(ev),sessions=int(max(k)+1),rows=rows)
    write('ig_summary',out);print(out)
if __name__=='__main__':run()
