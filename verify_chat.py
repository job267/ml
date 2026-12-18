from ask_smoke import *
examples=[]
for t,resp in [('我收到的商品坏了','是新买的耳机，想申请换货'),('我申请的退款怎么还没到账','退货退款，商家昨天签收了'),('请问能开增值税专用发票吗',''),('我的发票不对','')]:
    req=dict(text=t,mode='learned')
    a=send(req)
    assert a['score'] is not None
    out=[a]
    if resp and a['ask']:
        req['turns']=[dict(q=a['question'],r=resp)]
        out.append(send(req))
    examples.append(dict(input=t,reply=resp,path=out))
    print(t,[(o['question'],o['answer'],o['stopped']) for o in out],flush=True)
for d in [dict(mode='qwen',scene='busy',text='发票抬头开错了'),dict(mode='greedy',text='我买的东西有问题'),dict(mode='force',text='我的发票不对'),dict(mode='learned',text='还没有收到',prev='退款申请已通过',agent='您收到退款了吗')]:
    o=send(d)
    print(d['mode'],o.get('question'),o.get('answer'),flush=True)
Path('clarify_live_checks.json').write_text(json.dumps(examples,ensure_ascii=False),encoding='utf8')
