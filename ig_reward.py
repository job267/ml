"""Entropy in bits. Training reward depends on label; deployment never consumes it."""
import json
import numpy as np
from pathlib import Path
from question_rank import valid,tokens
def read(k):return json.loads(Path(k+'.json').read_bytes())
def write(k,x):Path(k+'.json').write_text(json.dumps(x,ensure_ascii=False),encoding='utf8')
def entropy(p):
    p=np.asarray(p,dtype=float)
    return -(p*np.log2(np.maximum(p,1e-12))).sum(-1)
def gains(d,ix):
    p=np.array(d['pre'])[ix];r=np.array(d['post'])[ix]
    y=np.array(d['y'])[ix];gold=np.eye(8)[y]
    dh=entropy(p)-entropy(r)
    db=((p-gold)**2-(r-gold)**2).sum(1)
    delta=(r.argmax(1)==y).astype(float)-(p.argmax(1)==y)
    return dh,db,delta
def repeat(x,q):
    b=tokens(q)
    return len(b&tokens(x))/max(1,len(b))
def gate(score,center):
    # Soft transition probability; not a calibrated user response rate.
    return 1/(1+np.exp(-np.clip((np.asarray(score)-center)/1.5,-30,30)))
def prepare():
    sim=read('ig_sim');t=read('raw/ig_q')
    assert t['idx']==sim['idx']
    center=float(np.median(sim['shuffled']))
    ix=sim['idx'];d=read('ig_episodes')['train']
    dh,db,delta=gains(d,ix)
    records=read('raw/ig_episodes_train')
    ok=np.array([[valid(q.strip()) for q in qs] for qs in t['questions']])
    dup=np.array([[repeat(records[i][0],q) for q in qs] for i,qs in zip(ix,t['questions'])])
    prob=gate(sim['scores'],center)*ok
    rewards={}
    for name,objective in [('entropy',dh/3),('guard',.3*dh/3+.5*db+.3*delta)]:
        reward=np.where(ok,prob*objective[:,None]-.04-.08*dup,-.65)
        rewards[name]=reward.tolist()
    write('ig_reward',dict(center=center,ok=ok.tolist(),dup=dup.tolist(),prob=prob.tolist(),rewards=rewards))
    print(center,float(ok.mean()),float(prob.std(1).mean()),np.mean(dh),np.mean(db))
if __name__=='__main__':prepare()
