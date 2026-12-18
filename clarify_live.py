"""Request handling for generated questions, including legacy router integration."""
import re,numpy as np
from scipy.special import softmax
from clarify_data import clean
def scrub(x):
    x=clean(x)[:96]
    return re.sub(r'[\d]{3,}|[a-zA-Z0-9_.+-]+@[a-zA-Z0-9_.-]+','[隐去]',x)
def ask_live(d,worker,vec,clf,labels,T,metrics):
    text=scrub(d['text'])
    if not text:raise ValueError
    prev=scrub(d.get('prev',''));agent=scrub(d.get('agent',''))
    ctx=('用户:'+prev[-42:]+'\n客服:'+agent[-44:]+'\n' if prev and agent else '')+'用户:'+text
    thread=d.get('turns',[])
    if len(thread)>2:raise ValueError
    users=[text]
    for turn in thread:
        q=scrub(turn['q']);r=scrub(turn['r'])
        if not q or not r:raise ValueError
        ctx='用户:'+users[-1][-42:]+'\n客服:'+q[-44:]+'\n用户:'+r
        users.append(r)
    thr=metrics['timing']['joint']['threshold']
    if d.get('mode')!='greedy':thr=metrics['timing']['limit']['threshold'][int('\n' in ctx)]
    force=d.get('mode')=='force' and len(thread)==0
    x=vec.transform(['。'.join(users)[-96:]])
    p=softmax(clf.decision_function(x)[0]/T['svm1' if thread else 'svm0'])
    stop=bool(thread and d.get('mode')!='greedy' and x.nnz and p.max()>=.9)
    info=worker({'threshold':thr,'context':ctx,'force':force,'allow':len(thread)<2 and not stop,'rank':d.get('mode')!='greedy'})
    if info is None:raise RuntimeError
    ask=info['score']>=thr
    question=info['question']
    repeat=question and any(re.sub(r'\W','',question)==re.sub(r'\W','',t['q']) for t in thread)
    if repeat:question=None
    if stop:answer=labels[int(p.argmax())]
    elif question:answer='等待补充'
    elif info['blocked'] or repeat:answer='问题未通过检查，建议转人工'
    elif ask:answer='达到追问上限，建议转人工'
    elif not x.nnz or p.max()<.55:answer='分类证据不足，建议转人工'
    else:answer=labels[int(p.argmax())]
    return dict(ask=bool(question),question=question,answer=answer,decision=ask,stopped=stop,forced=force,score=info['score'],threshold=thr,p=p.tolist(),round=len(thread))

