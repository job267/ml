"""Local GPU inference. No dialogue is written to disk."""
import json,sys,torch
from ask_model import m,generate,score
from clarify_data import safe
import re
from ask_beam import beam,pick
current=None
def use(name):
    global current
    if current!=name:
        m.restore(name);current=name
def clean_question(q):
    q=q.strip()
    if not (safe(q) and re.fullmatch(r'[^?？\n]{4,48}[?？]',q)):return None
    if re.search(r'密码|支付码|证件|身份证|银行卡|短信|验证码|卡号|住址|发给|二维码|转账|转款|加我|联系方式|个人信息|已经为您|帮您提交|已安排|姓名|给我发|发我|私信|身份证号|账号|收件人|[a-zA-Z]{3}',q):return None
    return q
for line in sys.stdin:
    try:
        req=json.loads(line)
        if isinstance(req,str):
            use('hybrid')
            res=m.logits([(req,0,0)])[:,m.codes][0].tolist()
        elif req.get('ig') in ('clarify','ig_entropy','ig_guard'):
            from question_rank import valid
            use(req['ig'])
            q=generate([req['context']])[0].strip()
            res={'question':clean_question(q) if valid(q) else None}
        else:
            use('clarify')
            x=req['context']
            z=score([x])[0]
            want=(z>=req['threshold'] or req['force']) and req['allow']
            raw=(pick(x,beam([x])[0]) if req.get('rank',True) else generate([x])[0]) if want else ''
            res={'score':z,'question':clean_question(raw) if want else None,'blocked':bool(want and not clean_question(raw))}
        print('SCORES '+json.dumps(res),flush=True)
    except Exception as ex:
        print('SCORES null',flush=True)

