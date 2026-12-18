import json,urllib.request,time
from pathlib import Path
base='http://127.0.0.1:8757'
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def send(d):
    req=urllib.request.Request(base+'/infer',data=json.dumps(d).encode(),headers={'Content-Type':'application/json','Origin':base})
    return json.load(opener.open(req,timeout=160))
if __name__=='__main__':
    tests=['我买的东西有问题','这个要怎么退','我申请的退款怎么还没到账','我想换一个','请问能开增值税专用发票吗','我收到的商品坏了','我买的空调不制冷了','怎么还没到','已经退回去一周了','想取消订单','我的发票不对','我想知道订单什么时候能送到']
    out=[]
    for t in tests:
        d=dict(mode='learned',text=t)
        o=send(d)
        out.append(dict(text=t,result=o))
        print(t,o['score'],o['question'],o['answer'],flush=True)
        Path('raw/smoke.json').write_text(json.dumps(out,ensure_ascii=False),encoding='utf8')
