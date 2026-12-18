import re
from clarify_data import safe
from collections import Counter
def valid(q):
    return bool(safe(q) and re.fullmatch(r'[^?？\n]{4,48}[?？]',q) and not re.search(r'密码|支付码|证件|身份证|银行卡|短信|验证码|卡号|住址|发给|二维码|转账|转款|加我|联系方式|个人信息|已经为您|帮您提交|已安排|姓名|给我发|发我|私信|身份证号|账号|收件人|[a-zA-Z]{3}|为您办理|我帮您|帮您操作',q))
def tokens(t):
    s=re.sub(r'请问|想问|您|我|的|呢|吗|是|了|亲|[^\u4e00-\u9fa5]','',t)
    return set(zip(s,s[1:]))
def pick(x,options):
    user=''.join(a[3:] for a in x.splitlines() if a.startswith('用户:'))
    prev=tokens(user)
    candidates=[]
    for i,t in enumerate(options):
        q=t.strip();b=tokens(q)
        if not valid(q) or not b:continue
        repeat=len(b&prev)/len(b)
        if repeat>=.8 or ('收到商品了吗' in q and re.search('收到|签收|收到了',user)):continue
        points=-.17*i-.9*repeat+.55*bool(re.search('什么|哪|怎么|多少|多久|还是|原因|几|是否|什么时间|具体',q))+.24*bool(prev&b)
        candidates.append((points,q))
    return max(candidates)[1] if candidates else ''

