"""Single-token intent routing. Run from this directory."""
import json, os, random, sys, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetensors.torch import load_file, save_file

seed=int(os.getenv('SEED','42'))
torch.manual_seed(seed)
root=os.getenv('QWEN_MODEL','../qwen_model')
out=Path(os.getenv('RUN_DIR','results'))
out.mkdir(exist_ok=True)
def read(split):
    return json.loads(Path('raw/'+split+'_clean.json').read_text(encoding='utf8'))
labels=json.loads(Path('labels.json').read_text(encoding='utf8'))
if len(sys.argv)==1: train,val,test=map(read,['train','val','test'])
if len(sys.argv)==1 and os.getenv('SMALL'):
    train=random.Random(42).sample(train,96)
bs=16
tok=AutoTokenizer.from_pretrained(root)
tok.padding_side='left'
model=AutoModelForCausalLM.from_pretrained(root,torch_dtype=torch.bfloat16).cuda().eval()
model.requires_grad_(False)
print(torch.cuda.get_device_name(),sum(p.numel() for p in model.parameters()))
ids=[tok.encode(x[0],add_special_tokens=False) for x in labels]
assert all(len(x)==1 for x in ids)
codes=torch.tensor([x[0] for x in ids],device='cuda')

class LoRA(nn.Module):
    def __init__(self,layer):
        super().__init__()
        self.base=layer
        self.A=nn.Linear(layer.in_features,8,bias=False,device='cuda')
        self.B=nn.Linear(8,layer.out_features,bias=False,device='cuda')
        nn.init.zeros_(self.B.weight)
    def forward(self,x):
        return self.base(x)+2*self.B(self.A(x.float())).to(x.dtype)

for block in model.model.layers:
    for key in ['q_proj','v_proj']:
        setattr(block.self_attn,key,LoRA(getattr(block.self_attn,key)))
params={k:v for k,v in model.named_parameters() if v.requires_grad}
print('trainable',sum(p.numel() for p in params.values()))
def prompt(x):
    t='请按用户当前主要诉求分派工单。只输出一个类别字母。\n'+'\n'.join(labels)+'\n用户：'+x
    return tok.apply_chat_template([dict(role='user',content=t)],tokenize=False,
                                   add_generation_prompt=True,enable_thinking=False)
def batch(rows):
    inputs=tok([prompt(x) for x,y,_ in rows],padding=True,return_tensors='pt',add_special_tokens=False).to('cuda')
    h=model.model(**inputs,use_cache=False).last_hidden_state[:,-1]
    return model.lm_head(h).float()
def get_y(rows):
    return torch.tensor([y for x,y,_ in rows],device='cuda')
@torch.no_grad()
def logits(rows):
    return torch.cat([batch(rows[i:i+bs]) for i in range(0,len(rows),bs)])
@torch.no_grad()
def restore(name):
    weights=load_file(str(out/(name+'.safetensors')))
    assert weights.keys()==params.keys()
    for k,p in params.items():
        p.copy_(weights[k])

def dump(name,obj):
    (out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def evaluate(name,rows):
    z=logits(rows)
    scores=z[:,codes]
    pred=scores.argmax(1)
    y=get_y(rows)
    cm=torch.bincount(y*8+pred,minlength=64).view(8,8)
    report=dict(correct=int((pred==y).sum()),accuracy=float((pred==y).float().mean()),
        macro_f1=float((2*cm.diag()/(cm.sum(0)+cm.sum(1))).mean()),
        raw_correct=int((z.argmax(1)==codes[y]).sum()),nll=float(F.cross_entropy(scores,y)),matrix=cm.tolist())
    dump(name,[dict(sid=sid,gold=labels[g],pred=labels[p],raw=tok.decode([r]),scores=s)
        for (x,g,sid),p,r,s in zip(rows,pred.tolist(),z.argmax(1).tolist(),scores.tolist())])
    print(name,report['accuracy'],report['macro_f1'],round(time.time()-t,2))
    return report

def fit(name,epochs,lr):
    rng=random.Random(seed)
    opt=torch.optim.AdamW(params.values(),lr=lr,weight_decay=0.)
    ref=torch.cat([batch(train[i:i+bs])[:,codes].detach() for i in range(0,len(train),bs)]) if name=='dpo' else None
    y=get_y(train)
    if ref is not None:
        neg=ref.masked_fill(F.one_hot(y,8).bool(),-torch.inf).argmax(1)
        dump('pairs',[dict(index=i,chosen=labels[c],rejected=labels[r]) for i,((x,c,_),r) in enumerate(zip(train,neg.tolist()))])
    for epoch in range(epochs):
        idx=list(range(len(train)))
        rng.shuffle(idx)
        losses=[]
        for start in range(0,len(idx),bs):
            if start%800==0: print(name,start,round(time.time()-t,1))
            ix=idx[start:start+bs]
            z=batch([train[i] for i in ix])
            if ref is None:
                loss=F.cross_entropy(z,codes[y[ix]])
            else:
                delta=z[:,codes]-ref[ix]
                margin=delta[range(len(ix)),y[ix]]-delta[range(len(ix)),neg[ix]]
                loss=-F.logsigmoid(.2*margin).mean()
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params.values(),1.)
            opt.step()
            losses.append(loss.item())
        trace.append(dict(stage=name,epoch=epoch+1,losses=losses,mean=sum(losses)/len(losses)))
        print(name,epoch+1,trace[-1]['mean'])
        dump('history',trace)
    save_file({k:p.detach().cpu() for k,p in params.items()},str(out/(name+'.safetensors')))

if __name__=='__main__':
    if len(sys.argv)>1:
        if sys.argv[1]!='original':
            restore(sys.argv[1])
        print(labels[int(logits([(sys.argv[2],0,0)])[:,codes].argmax())])
    else:
        t=time.time()
        trace=[]
        results={}
        def record(name):
            results[name]=[evaluate(name+'_'+tag,rows) for tag,rows in [('val',val),('test',test)]]
            dump('metrics',results)
        if seed==42 and not os.getenv('SMALL'): record('original')
        fit('sft',1,1e-4)
        record('sft')
        if len(sys.argv)==1 and os.getenv('SMALL'): sys.exit(0)
        fit('continued',1,2e-5)
        record('continued')
        restore('sft')
        fit('dpo',1,2e-5)
        record('dpo')
        dump('runtime',dict(seconds=time.time()-t,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
             gpu=torch.cuda.get_device_name(),torch=torch.__version__))



