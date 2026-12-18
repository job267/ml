from ig_model import *
from ig_reward import valid,repeat
def run():
    d=read('raw/ig_episodes_test')
    ix=[i for i,r in enumerate(d) if suffix(r)]
    contexts=['用户:'+d[i][0] for i in ix]
    out={'template':['请问您想办理什么，订单目前到了哪一步？']*len(ix)}
    for k in ['clarify','ig_entropy','ig_guard']:
        m.restore(k);out[k]=generate(contexts);print(k,flush=True)
    write('raw/ig_predictions',out)
    freeze_base()
    logs=read('raw/ig_observed_test')
    a=[(r[4],suffix(r)) for r in logs if suffix(r)]
    j=judge(a+[(q,a[(i+1)%len(a)][1]) for i,(q,_) in enumerate(a)])
    result=dict(idx=ix,matched=j[:len(a)],shuffled=j[len(a):],models={})
    for k,qs in out.items():
        scores=judge([(q,suffix(d[i])) for i,q in zip(ix,qs)])
        result['models'][k]=dict(scores=scores,ok=[bool(valid(q.strip())) for q in qs],dup=[repeat(d[i][0],q) for i,q in zip(ix,qs)],unique=len(set(qs)),changed=sum(x!=y for x,y in zip(out['clarify'],qs)))
        print(k,result['models'][k]['unique'],flush=True)
    write('ig_eval',result)
if __name__=='__main__':run()
