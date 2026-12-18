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
    z=m.batch([m.train[i] for i in ix])[:,m.codes]
    delta=z-ref[ix]
    margins=delta.gather(1,y[ix,None])-delta
    loss=-F.logsigmoid(.2*margins[~mask[ix]]).mean()
    assert torch.isfinite(loss)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.params.values(),1.)
    opt.step()
    losses.append(loss.item())
    if start%800==0:print(start,time.time()-m.t)
m.save_file({k:p.detach().cpu() for k,p in m.params.items()},str(m.out/'multi.safetensors'))
m.dump('multi_metrics',dict(ref_correct=int((ref.argmax(1)==y).sum()),losses=losses,
    val=m.evaluate('multi_val',m.val),test=m.evaluate('multi_test',m.test),seconds=time.time()-m.t))

