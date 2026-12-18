"""Verify timing and text-overlap summaries without raw customer messages."""
import json,numpy as np
from pathlib import Path
from sklearn.metrics import f1_score,precision_score,recall_score,average_precision_score,confusion_matrix
def read(k):return json.loads(Path(k+'.json').read_bytes())
a=read('clarify_audit');m=read('clarify_metrics')
y=np.array(a['ytest'],bool);g=np.array(a['test_history'],int)
assert len(y)==884 and sum(y)==181 and len(set(a['group']))==488
for name,rec in m['timing'].items():
    z=np.array(a['scores']['joint' if name=='limit' else name][1])
    t=rec['threshold']
    p=z>=(np.array(t)[g] if name=='limit' else t)
    assert confusion_matrix(y,p).tolist()==rec['matrix']
    assert np.allclose([rec['f1'],rec['precision'],rec['recall']],[f1_score(y,p),precision_score(y,p),recall_score(y,p)])
    if name!='limit':assert abs(average_precision_score(y,z)-rec['ap'])<1e-8
for name,vals in a['overlap'].items():
    v=m['ranked'] if name=='ranked' else m['generation'][name]
    assert len(vals)==181 and abs(np.mean(vals)-v['overlap'])<1e-8
print('Verified timing, confusion matrices, AP and question overlap.')
