import json,re,hashlib,collections,unicodedata
from pathlib import Path
def read(split):
    return json.loads(Path('raw/'+split+'.json').read_bytes())
def clean(s):
    s=unicodedata.normalize('NFKC',re.sub(r'\s+','',s))
    s=re.sub(r'https?://[A-Za-z0-9./?%=&_+-]+|[\w.-]+@[\w.-]+|\d{5,}', '#',s)
    return s[:96]
names=['保修返修及退换货政策','配送周期','修改订单','如何取消订单','订单状态解释','正常退款周期','发票退换修改','返回方式']
seen=set();sessions=set();stats={}
for split in ['train','val','test']:
    rows=[];d=read(split);count=collections.Counter()
    for r in d:
        sid=r['Session_id']
        assert sid not in sessions
        sessions.add(sid)
        if r['QRole']!='用户':continue
        turns={int(t['turn']):t['utterance'] for t in r['Dialogue'] if t['speaker']=='Q'}
        for a in r['QA']:
            if a.get('intent') not in names:continue
            count['selected']+=1
            s=clean('。'.join(turns[i] for i in sorted(set(map(int,a['QueSummUttIDs']))) if i in turns))
            key=re.sub('[^一-龥a-zA-Z0-9]','',s).lower()
            if len(key)<5:count['short']+=1;continue
            if key in seen:count['duplicate']+=1;continue
            seen.add(key)
            rows.append([s,names.index(a['intent']),hashlib.sha256(str(sid).encode()).hexdigest()[:16]])
    stats[split]=dict(dialogues=len(d),counts=dict(count),n=len(rows),classes=[sum(r[1]==k for r in rows) for k in range(8)],sessions=len(set(r[2] for r in rows)),sha256=hashlib.sha256(Path('raw/'+split+'.json').read_bytes()).hexdigest())
    print(stats[split])
    Path('raw/'+split+'_clean.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
Path('stats.json').write_text(json.dumps(stats,indent=2))
Path('labels.json').write_text(json.dumps([chr(65+i)+' '+s for i,s in enumerate(names)],ensure_ascii=False),encoding='utf8')
