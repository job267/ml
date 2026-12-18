"""Joint next-action and next-question adapter, separate from the intent classifier."""
import train as m
import torch,json,time,random
from torch.nn import functional as F
from pathlib import Path
from clarify_data import read
tok=m.tok
def encode(x):return tok.encode(x,add_special_tokens=False)
def prompt(x):
    user='你是电商客服。根据对话判断是否需要澄清。需要则输出Y并换行追问一个具体问题，否则只输出N。不要索要个人信息。\n'+x
    return tok.apply_chat_template([dict(role='user',content=user)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
Y,N=encode('Y')[0],encode('N')[0]
assert len(encode('Y'))==len(encode('N'))==1
def score(texts):
    res=[]
    with torch.no_grad():
        for i in range(0,len(texts),12):
            inp=tok([prompt(x) for x in texts[i:i+12]],padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
            h=m.model.model(**inp,use_cache=False).last_hidden_state[:,-1]
            z=m.model.lm_head(h).float()
            res.extend((z[:,Y]-z[:,N]).tolist())
    return res
@torch.no_grad()
def generate(texts):
    answers=[]
    for i in range(0,len(texts),12):
        inp=tok([prompt(x)+'Y\n' for x in texts[i:i+12]],padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
        ids=m.model.generate(**inp,do_sample=False,max_new_tokens=30,pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,use_cache=True,temperature=None,top_p=None,top_k=None)
        answers+=tok.batch_decode(ids[:,inp.input_ids.shape[1]:],skip_special_tokens=True)
    return answers
def fit():
    t=time.time()
    rows=read('clarify_train')
    pos=[r for r in rows if r[1]]
    rng=random.Random(42)
    sample=pos+rng.sample([r for r in rows if not r[1]],len(pos))
    rng.shuffle(sample)
    opt=torch.optim.AdamW(m.params.values(),lr=8e-5,weight_decay=0)
    examples=[]
    for text,q,_,_ in sample:
        src=encode(prompt(text))
        tgt=[Y]+encode('\n')+encode(q)+[tok.eos_token_id] if q else [N,tok.eos_token_id]
        examples.append((src+tgt[:-1],tgt))
    losslog=[]
    for start in range(0,len(examples),10):
        batch=examples[start:start+10]
        size=max(len(x) for x,y in batch)
        ids=[];mask=[];targets=[];ii=[];jj=[];weights=[]
        for b,(x,y) in enumerate(batch):
            ids.append(x+[tok.pad_token_id]*(size-len(x)))
            mask.append([1]*len(x)+[0]*(size-len(x)))
            ii.extend([b]*len(y));jj.extend(range(len(x)-len(y),len(x)))
            targets.extend(y);weights.extend([1.]+[1/(len(y)-1)]*(len(y)-1))
        h=m.model.model(input_ids=torch.tensor(ids,device='cuda'),attention_mask=torch.tensor(mask,device='cuda'),use_cache=False).last_hidden_state
        z=m.model.lm_head(h[ii,jj]).float()
        loss=(F.cross_entropy(z,torch.tensor(targets,device='cuda'),reduction='none')*torch.tensor(weights,device='cuda')).sum()/(2*len(batch))
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(m.params.values(),1.)
        opt.step();losslog.append(loss.item())
        if start%500==0:print(start,loss.item(),round(time.time()-t,2),flush=True)
    m.save_file({k:p.detach().cpu() for k,p in m.params.items()},str(m.out/'clarify.safetensors'))
    m.dump('clarify_fit',dict(loss=losslog,seconds=time.time()-t,peak_MiB=torch.cuda.max_memory_allocated()/2**20))
def evaluate(name):
    for split in ['val','test']:
        rows=read('clarify_'+split)
        x=[r[0] for r in rows]
        p=score(x)
        res={'scores':p}
        if name=='joint':res['short']=score([t.split('\n')[-1] for t in x])
        if split=='test':
            pos=[r[0] for r in rows if r[1]]
            res['questions']=generate(pos)
            if name=='joint':res['short_questions']=generate([t.split('\n')[-1] for t in pos])
        Path('raw/'+name+'_'+split+'_eval.json').write_text(json.dumps(res,ensure_ascii=False),encoding='utf8')
        print(name,split,len(p),flush=True)
if __name__=='__main__':
    import sys
    if 'base' in sys.argv:evaluate('base')
    elif 'eval' in sys.argv:m.restore('clarify');evaluate('joint')
    else:
        fit()
        evaluate('joint')

