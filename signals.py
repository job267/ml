"""Create text-free episode states. Only run for rebuilding the GPU dataset."""
import json,joblib
from pathlib import Path
import numpy as np
def read(k):return json.loads(Path(k+'.json').read_bytes())
v,svm=joblib.load('raw/local_svm.joblib')
out={}
for split in ('val','test'):
    a=read('raw/'+split+'_first');b=read('raw/'+split+'_clean')
    d=dict(y=[r[1] for r in b],sid=[r[2] for r in b],extra=[x[0]!=y[0] for x,y in zip(a,b)])
    for tag,rows in [('0',a),('1',b)]:
        d['svm'+tag]=svm.decision_function(v.transform([r[0] for r in rows])).tolist()
        for name in ('continued','dpo','hybrid'):
            scores=read('results/'+name+('_first_' if tag=='0' else '_')+split)
            assert [(r['sid'],ord(r['gold'][0])-65) for r in scores]==[(r[2],r[1]) for r in rows]
            d[name+tag]=[r['scores'] for r in scores]
    # A failed clarification leaves the observation unchanged.
    for model in ('svm','continued','dpo','hybrid'):
        for i,changed in enumerate(d['extra']):
            if not changed:d[model+'1'][i]=d[model+'0'][i]
    out[split]=d
Path('episodes.json').write_text(json.dumps(out))

