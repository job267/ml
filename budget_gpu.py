import train as m
import json,time,torch
m.restore('hybrid')
orig=m.prompt
def variant(x):
    t='请按用户当前主要诉求分派工单。只输出一个类别字母。\n'+'\n'.join(order)+'\n用户：'+x
    return m.tok.apply_chat_template([dict(role='user',content=t)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
result={}
for split in ['val','test']:
    first=json.loads(open('raw/'+split+'_first.json',encoding='utf8').read())
    full=m.read(split)
    def lengths(rows):return [len(m.tok.encode(m.prompt(x),add_special_tokens=False)) for x,_,_ in rows]
    m.prompt=orig
    res={'full':lengths(full),'first':lengths(first)}
    for j,order in enumerate([m.labels[::-1],m.labels[4:]+m.labels[:4]]):
        m.prompt=variant
        start=time.time()
        res[str(j)]=m.logits(first)[:,m.codes].tolist()
        res['len'+str(j)]=lengths(first)
        print(split,j,round(time.time()-start,2))
    result[split]=res
m.dump('budgets',result)
