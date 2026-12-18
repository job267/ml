from ask_model import *
from question_rank import pick
@torch.no_grad()
def beam(texts):
    options=[]
    for i in range(0,len(texts),4):
        inp=tok([prompt(x)+'Y\n' for x in texts[i:i+4]],padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
        ids=m.model.generate(**inp,do_sample=False,num_beams=4,num_return_sequences=4,max_new_tokens=28,pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,use_cache=True,temperature=None,top_p=None,top_k=None,early_stopping=True)
        qs=tok.batch_decode(ids[:,inp.input_ids.shape[1]:],skip_special_tokens=True)
        options.extend([qs[j:j+4] for j in range(0,len(qs),4)])
    return options
if __name__=='__main__':
    m.restore('clarify')
    x=[r[0] for r in read('clarify_test') if r[1]]
    opts=beam(x)
    res=[pick(t,o) for t,o in zip(x,opts)]
    Path('raw/ranked.json').write_text(json.dumps(res,ensure_ascii=False),encoding='utf8')
    print(len(res),sum(bool(r) for r in res))
