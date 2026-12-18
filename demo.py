"""Live local routing. Uses only the SVM until a model call is needed."""
import sys,os,json,re,unicodedata,subprocess
from pathlib import Path
import joblib
from routing import load,design,feat,features,np
def run(text,mode,expert):
    # Load only the locally fitted SVM, never arbitrary third-party pickle files.
    vec,clf=joblib.load('raw/local_svm.joblib')
    text=unicodedata.normalize('NFKC',re.sub(r'\s+','',text))
    text=re.sub(r'https?://[A-Za-z0-9./?%=&_+-]+|[\w.-]+@[\w.-]+|\d{5,}', '#',text)[:96]
    if not text or not vec.transform([text]).nnz:return '转人工（无有效特征）'
    z=clf.decision_function(vec.transform([text]))
    labels=load('labels')
    x=feat(z);gap=x[0,1]
    group=load('routes')[expert+'_0.25_0.02']
    print('SVM',labels[int(z.argmax())],'分差',round(gap,3))
    if mode in ['cascade','review']:
        a=(1 if mode=='cascade' else 2) if gap<group[mode]['threshold'] else 0
        m=None
    else:
        if mode=='sampled':m=load('sampled_0.5')
        elif mode in ['busy','standard']:m=load('router_'+expert+('_busy' if mode=='busy' else ''))
        else:raise ValueError(mode)
        a=int((design(x,m['mx'])@m['W']).argmax())
    if a==0:return labels[int(z.argmax())]
    if a==2:return '转人工'
    print('调用 Qwen3',expert,flush=True)
    proc=subprocess.run([os.getenv('GPU_PYTHON',sys.executable),'worker.py',expert],
            input=text,encoding='utf8',capture_output=True,env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONPATH=os.getenv('GPU_LIB',os.getenv('PYTHONPATH',''))))
    if proc.returncode:raise RuntimeError(proc.stderr)
    u=np.array([json.loads(proc.stdout.strip().splitlines()[-1])])
    print('Qwen',labels[int(u.argmax())])
    if m is not None:
        a=int((design(features(z,u)[1],m['mb'])@m['V']).argmax())
    return [labels[int(z.argmax())],labels[int(u.argmax())],'转人工'][a]
if __name__=='__main__':
    mode=sys.argv[1];expert=sys.argv[2]
    assert expert in ['continued','dpo'] and (mode!='sampled' or expert=='continued')
    print('建议',run(sys.argv[3],mode,expert))

