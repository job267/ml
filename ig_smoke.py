from ask_smoke import send
from ig_reward import write
for t,a in [('怎么还没到','我想知道订单什么时候送到')]:
    rows={}
    for k in ('clarify','ig_entropy','ig_guard'):
        d=dict(mode='ig',policy=k,text=t)
        q=send(d)['question'];print(t,k,q,flush=True)
        if q:
            r=send(dict(**d,reply=a));assert r['question']==q and r['H'][0]!=r['H'][1]
            rows[k]=r
    if len(rows)==3:
        write('ig_demo',dict(text=t,reply=a,rows=rows));break
else:raise ValueError('no complete demo')
