"""Weak labels from CSDS speaker changes. No future text in features."""
import json,re,unicodedata,hashlib,collections
from pathlib import Path
def clean(t):
    t=unicodedata.normalize('NFKC',re.sub(r'\s+','',t))
    t=re.sub(r'http\S+|[\w.-]+@[\w.-]+|[0-9]{3,}|[a-zA-Z0-9_-]{7,}','[隐去]',t)
    return re.sub(r'[<>]','',t)
private=r'姓名|称呼|账号|帐号|电话|手机号码|收件人|联系人|订单号|地址|证件|身份证|验证码|银行卡|密码|联系方式|邮箱|微信|QQ|截图|照片|图片|链接|号码|单号|真实姓名|发一下|提供下|发下|发给我'
def safe(s):return not re.search(private+r'|\[|\]|[0-9]{3}|https?|www\.|<|>|\*|@|#',s,re.I)
def label(lines):
    for t in lines:
        if re.search('还有其|其他.*帮|什么.*帮|帮到|为您服务|联系到|还有什么|还有问题|帮.*解决|评价|满意|打扰|还在吗|还在线|稍等|辛苦|感谢|咨询之前|请问您在|可以吗|可以么|好不好|好吗|好么|您看行|是否还有|麻烦您|您在吗|还需要|还有别|很高兴|在吗|帮您处理|继续等待|是否方便|稍后|您看呢|可以不|行吗|是否认可',t):continue
        for s in re.split(r'[。!;?]',t):
            s=re.sub('^(亲爱[的哒滴]|亲|您好|您好亲|亲亲|嗯嗯|请稍等)[ ,~:]*','',s)
            if 5<=len(s)<=44 and safe(s) and re.search('吗$|么$|嘛$|哪|什么|如何|怎么|几[天次件个]|多久|多少|是否|是不是|有没有|还是|为何|为什么|什么情况|能否|什么时候|哪里|怎样',s) and re.search('订单|发票|退款|退[货款回]|换[货新]|问题|收到|商品|签收|取消|下单|配送|快递|送货|购买|申请|付款|支付|取件|售后|时间|原因|故障|安装|使用|包装|维修|退换|返修|价保|物流|发货|产品|送达|收到|损坏|操作|多久|情况|显示|金额|型号|寄回|退掉|哪个|几件|优惠|余额|东西|商家|价格|改成|哪款|什么时候|发出|更换|送到|到货|收货|质量|破损|颜色|尺寸|开具|联系您|款项|修理|拆封|少了|配件',s):
                if re.search('这[个件款笔张]|该订单|这单|这个|这笔|本单|上面|以上|此订单|此商品|这款|这件|哪个单|二维码|这个吗|下方|确认下订单|您的订单吗|怎么了|具体描述|简单描述|什么问题.*咨询|您是什么问题|订单是吗|发过来|提供|客服为您|满意|是否同意|提交|为您申请|给您申请|给您安排|帮您申请|帮您取消|给您取消|帮您操作|给您操作|建议|因为|如果|所以|只要|不能|无法|一般|您可以|没办法|具体以|咨询一下客服|不支持|不好意思|为您催|帮您催|帮您反馈|下次|还请|耐心|给您带来|再次|好的,|非常|已经为您|请您放心|特价|感谢|请谅解|尽快|满意|规则|是否可以为您|怎么办$',s):continue
                return s+'？'
    text=''.join(lines)
    if not re.search('[?吗么]|是否|请问|哪|麻烦|提供|帮到|稍等|感谢|咨询之前|高兴|其他|还有什么|核实一下|给我|发一下|核实下|发下|发来|截图|亲亲',text) and len(text)>=12 and re.search('您可以|建议|需要|已经|会为|无法|不能|可以的|支持|正常|预计|系统|成功|完成|帮您|为您|退回|可以在|会在|无法|查询到|已为|显示|处理|不可以|直接|安排',text):return ''
    return None
def read(k):return json.loads(Path('raw/'+k+'.json').read_bytes())
def make():
    seen=set();stats={}
    for split in ['train','val','test']:
        rows=[]
        for r in read(split):
            if r['QRole']!='用户':continue
            turns=[]
            for t in r['Dialogue']:
                s=clean(t['utterance']);role=t['speaker']
                if not turns or turns[-1][0]!=role:turns.append((role,[]))
                turns[-1][1].append(s)
            for i in range(len(turns)-1):
                if turns[i][0]!='Q' or turns[i+1][0]!='A':continue
                u='。'.join(turns[i][1])[-90:]
                if len(re.sub('[^一-龥]','',u))<4 or re.fullmatch('你好.*客服|人工客服.*|.*谢谢.*|.*再见.*',u):continue
                a=label(turns[i+1][1])
                if a is None:continue
                history=''
                if i>=2 and turns[i-2][0]=='Q':
                    history='用户:'+'。'.join(turns[i-2][1])[-42:]+'\n客服:'+'。'.join(turns[i-1][1])[-44:]+'\n'
                x=history+'用户:'+u
                key=re.sub('[^一-龥a-z0-9]','',x)
                if key in seen:continue
                seen.add(key)
                rows.append([x,a,hashlib.sha256(str(r['Session_id']).encode()).hexdigest()[:16],i+2<len(turns)])
        stats[split]=[len(rows),sum(bool(v[1]) for v in rows),sum(bool(v[1]) and v[3] for v in rows),sum('\n' in v[0] for v in rows)]
        print(split,stats[split])
        Path('raw/clarify_'+split+'.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
    Path('clarify_stats.json').write_text(json.dumps(stats))
if __name__=='__main__':make()

