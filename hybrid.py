"""Exploratory ablation. Keep the same SFT checkpoint and batch order."""
import train as m
import torch,random,time,json
from torch.nn import functional as F
assert m.seed==42 and len(m.train)==4926
m.t=time.time()
m.restore('sft')
y=m.get_y(m.train)
mask=F.one_hot(y,8).bool()
with torch.no_grad():
    ref=torch.cat([m.batch(m.train[i:i+m.bs])[:,m.codes] for i in range(0,len(y),m.bs)])
neg=ref.masked_fill(mask,-torch.inf).argmax(1)
pairs=json.loads((m.out/'pairs.json').read_bytes())
assert [m.labels[j] for j in neg.tolist()]==[r['rejected'] for r in pairs]
print('reference',int((ref.argmax(1)==y).sum()))
opt=torch.optim.AdamW(m.params.values(),lr=2e-5,weight_decay=0.)
idx=list(range(len(y)))
random.Random(42).shuffle(idx)
losses=[]
for start in range(0,len(y),m.bs):
    ix=idx[start:start+m.bs]
    raw=m.batch([m.train[i] for i in ix])
    z=raw[:,m.codes]
    delta=z-ref[ix]
    margins=delta.gather(1,y[ix,None])-delta
    pair=-F.logsigmoid(.2*margins.gather(1,neg[ix,None])).mean()
    ce=F.cross_entropy(raw,m.codes[y[ix]])
    brier=(z.softmax(1)-mask[ix].float()).square().sum(1).mean()
    loss=pair+ce+0.5*brier
    assert torch.isfinite(loss)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.params.values(),1.)
    opt.step()
    losses.append(loss.item())
    if start%800==0:print(start,time.time()-m.t)
m.save_file({k:p.detach().cpu() for k,p in m.params.items()},str(m.out/'hybrid.safetensors'))
m.dump('hybrid_metrics',dict(ref_correct=int((ref.argmax(1)==y).sum()),losses=losses,
    val=m.evaluate('hybrid_val',m.val),test=m.evaluate('hybrid_test',m.test),seconds=time.time()-m.t))


for name in ['continued','dpo','hybrid']:
    m.restore(name)
    for split in ['val','test']:
        rows=json.loads(open('raw/'+split+'_first.json',encoding='utf8').read())
        m.evaluate(name+'_first_'+split,rows)
m.dump('hybrid_time',dict(seconds=time.time()-m.t,peak=torch.cuda.max_memory_allocated()/2**20))
