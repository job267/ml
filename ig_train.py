from ig_model import *
def logp(batch):
    size=max(len(x)+len(y)-1 for x,y in batch)
    ids=torch.full((len(batch),size),tok.pad_token_id,device='cuda')
    rows=[];cols=[];targets=[]
    for i,(x,y) in enumerate(batch):
        seq=x+y[:-1]
        ids[i,:len(seq)]=torch.tensor(seq)
        rows.extend([i]*len(y));cols.extend(range(len(x)-1,len(seq)));targets.extend(y)
    h=m.model.model(input_ids=ids,attention_mask=ids.ne(tok.pad_token_id).long(),use_cache=False).last_hidden_state
    return -torch.nn.functional.cross_entropy(m.model.lm_head(h[rows,cols]).float(),torch.tensor(targets,device='cuda'),reduction='none')
def fit():
    data=read('raw/ig_episodes_train');q=read('raw/ig_q');r=read('ig_reward')
    pairs=[]
    for i,qs in zip(q['idx'],q['questions']):
        for a in qs:
            y=encode(a)
            pairs.append((encode(inp(data[i][0])),y+[tok.eos_token_id] if len(y)<23 else y))
    batches=[pairs[i:i+8] for i in range(0,len(pairs),8)]
    m.restore('clarify')
    with torch.no_grad():refs=[logp(b).cpu() for b in batches]
    hist={}
    for name,R in r['rewards'].items():
        m.restore('clarify')
        opt=torch.optim.AdamW(m.params.values(),lr=6e-6,weight_decay=0)
        R=np.array(R);A=((R-R.mean(1,keepdims=True))/R.std(1,keepdims=True).clip(.03)).flatten()
        hist[name]=[]
        for i,(b,ref) in enumerate(zip(batches,refs)):
            opt.zero_grad()
            a=torch.tensor(np.concatenate([np.full(len(y),v/len(y)) for v,(_,y) in zip(A[i*8:],b)]),device='cuda',dtype=torch.float32)
            ratio=(logp(b)-ref.cuda()).clamp(-10,10).exp()
            loss=-torch.minimum(a*ratio,a*ratio.clamp(.8,1.2)).sum()/len(b)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(m.params.values(),1.,error_if_nonfinite=True)
            opt.step()
            hist[name].append([loss.item(),norm.item(),((ratio-1).abs()>.2).float().mean().item()])
            if i%60==0:print(name,i,hist[name][-1],flush=True)
        m.save_file({k:p.detach().cpu() for k,p in m.params.items()},str(m.out/('ig_'+name+'.safetensors')))
        write('ig_fit',hist)
if __name__=='__main__':fit()
