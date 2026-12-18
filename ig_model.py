"""Generate questions from the SFT policy. A frozen separate forward pass scores question/evidence compatibility."""
from ask_model import m,torch,tok,prompt,encode,generate
import json,time,random,numpy as np
from pathlib import Path
def read(k):return json.loads(Path(k+'.json').read_bytes())
def write(k,x):Path(k+'.json').write_text(json.dumps(x,ensure_ascii=False),encoding='utf8')
def inp(u):return prompt('用户:'+u)+'Y\n'
@torch.no_grad()
def sample(xs):
    output=[]
    for s in range(0,len(xs),10):
        inputs=tok([inp(u) for u in xs[s:s+10]],add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
        ids=m.model.generate(**inputs,num_return_sequences=4,do_sample=True,temperature=1.,top_k=0,top_p=1.,max_new_tokens=23,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,use_cache=True)
        qs=tok.batch_decode(ids[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)
        output.extend([qs[i:i+4] for i in range(0,len(qs),4)])
        if s%100==0:print('sample',s,flush=True)
    return output
def freeze_base():
    with torch.no_grad():
        for k,p in m.params.items():
            if '.B.' in k:p.zero_()
def judge_prompt(q,v):
    t='判断下面的回答能否提供与问题相关的信息。能回答或部分回答输出Y，无关或信息不足输出N。只输出一个字母。\n问题：'+q+'\n回答：'+v
    return tok.apply_chat_template([dict(role='user',content=t)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
@torch.no_grad()
def judge(pairs):
    # Caller must first disable the adapter. No labels or downstream predictions in this pass.
    z=[]
    for i in range(0,len(pairs),16):
        a=tok([judge_prompt(q,v) for q,v in pairs[i:i+16]],add_special_tokens=False,padding=True,return_tensors='pt').to('cuda')
        h=m.model.model(**a,use_cache=False).last_hidden_state[:,-1]
        scores=m.model.lm_head(h).float()
        z.extend((scores[:,encode('Y')[0]]-scores[:,encode('N')[0]]).tolist())
    return z
def suffix(r):return r[1][len(r[0]):].lstrip('。')
def run():
    torch.manual_seed(72);m.restore('clarify')
    d=read('raw/ig_episodes_train')
    idx=random.Random(72).sample([i for i,r in enumerate(d) if len(suffix(r))>=3 and len(r[0])>=3],480)
    questions=sample([d[i][0] for i in idx])
    write('raw/ig_q',dict(idx=idx,questions=questions))
    freeze_base()
    logs=read('raw/ig_observed_train')
    natural=[(r[4],suffix(r)) for r in logs if len(suffix(r))>0]
    contrast=[(q,natural[(i+1)%len(natural)][1]) for i,(q,v) in enumerate(natural)]
    j=judge(natural+contrast)
    r=judge([(q,suffix(d[i])) for i,group in zip(idx,questions) for q in group])
    write('ig_sim',dict(idx=idx,matched=j[:len(natural)],shuffled=j[len(natural):],scores=np.array(r).reshape(-1,4).tolist()))
    print('done',len(idx),np.mean(j[:len(natural)]),np.mean(j[len(natural):]))
if __name__=='__main__':run()
