import json,hashlib
from pathlib import Path
from prepare import clean,read,names
for split in ('val','test'):
    lookup={}
    for r in read(split):
        if r['QRole']!='用户':continue
        sid=hashlib.sha256(str(r['Session_id']).encode()).hexdigest()[:16]
        turns={int(t['turn']):t['utterance'] for t in r['Dialogue'] if t['speaker']=='Q'}
        for a in r['QA']:
            if a.get('intent') not in names:continue
            parts=[turns[i] for i in sorted(set(map(int,a['QueSummUttIDs']))) if i in turns]
            if parts:
                lookup.setdefault((clean('。'.join(parts)),names.index(a['intent']),sid),clean(parts[0]))
    data=read(split+'_clean')
    first=[[lookup[tuple(row)],*row[1:]] for row in data]
    print(split,len(first),sum(a!=b for a,b in zip(first,data)))
    Path('raw/'+split+'_first.json').write_text(json.dumps(first,ensure_ascii=False),encoding='utf8')

