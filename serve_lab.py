"""Local inference with a lazy GPU worker. No remote endpoint, no request log."""
from adaptive import *
from clarify_live import ask_live, scrub
import os,re,sys,subprocess,threading,joblib,unicodedata
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit
port=int(os.getenv('LAB_PORT','8757'))
vec,clf=joblib.load('raw/local_svm.joblib')
R=load('adaptive_results')
labels=load('labels')
lock=threading.Lock()
proc=None
def clean(t):
    s=unicodedata.normalize('NFKC',re.sub(r'\s+','',t))
    return re.sub(r'https?://[A-Za-z0-9./?%=&_+-]+|[\w.-]+@[\w.-]+|\d{5,}', '#',s)[:96]
def qwen(text):
    global proc
    with lock:
        if proc is None or proc.poll() is not None:
            proc=subprocess.Popen([os.getenv('GPU_PYTHON',sys.executable),'-u','clarify_worker.py','live'],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,encoding='utf8',
                env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONPATH=os.getenv('GPU_LIB',os.getenv('PYTHONPATH',''))))
        proc.stdin.write(json.dumps(text)+'\n');proc.stdin.flush()
        for line in proc.stdout:
            if line.startswith('SCORES '):
                value=json.loads(line[7:])
                if value is None:raise RuntimeError('inference failed')
                return value if isinstance(text,dict) else np.array(value)[None,:]
        raise RuntimeError('GPU worker failed')
def live(d):
    if d.get('mode')=='ig':
        from ig_reward import entropy,repeat
        t=scrub(d['text']);a=scrub(d.get('reply',''));k=d['policy']
        if not t or k not in ('clarify','ig_entropy','ig_guard'):raise ValueError
        q=qwen(dict(ig=k,context='用户:'+t))['question']
        if a and not q:raise ValueError
        p=softmax(clf.decision_function(vec.transform([t,(t+'。'+a)[:96] if a else t]))/.38776496136713695,axis=1)
        return dict(question=q,pre=p[0].tolist(),post=p[1].tolist(),H=entropy(p).tolist(),dup=repeat(t,q) if q else 0)
    if d.get('mode') in ('learned','force','greedy'):
        return ask_live(d,qwen,vec,clf,labels,R['temps'],load('clarify_metrics'))
    text=clean(d['text'])
    if not text:raise ValueError
    scenario=d['scene'];run=R['runs'][scenario]['rl']
    events=[];calls=0;mode=d.get('mode','rl')
    for i in range(2):
        if i:
            if not d.get('reply','').strip():
                q=qwen(dict(context='用户:'+scrub(text),threshold=0,allow=True,force=True))
                if not q or not q.get('question'):
                    return dict(events=events,answer='追问未通过检查，建议转人工复核',calls=calls+1)
                return dict(events=events,answer='请补充信息',ask=True,question=q['question'],calls=calls+1)
            text=clean(text+'。'+d['reply'])
        v=vec.transform([text])
        if not v.nnz:return dict(events=events,answer='转人工 · 未识别到有效特征',calls=calls)
        s=softmax(clf.decision_function(v)/R['temps']['svm'+str(i)],axis=1)
        for j in range(2):
            k=i*2+j
            if j:
                q=softmax(qwen(text)/R['temps']['hybrid'+str(i)],axis=1)
                calls+=1
                x=states(s,q)[1]
            else:x=features(s)
            act=A[k][int((norm(x,R['par'][k])@run['W'][k]).argmax())]
            p=s if j==0 else q
            if mode=='qwen':act=1
            if mode=='rule':
                pa,pq,ph=R['runs'][scenario]['rule']['cut']
                if i==0 and not j and s.max()<pa:act=2
                elif not j and s.max()<pq:act=1
                else:act=3 if p.max()<ph else j
            events.append(dict(step=k,prob=p[0].tolist(),action=act))
            if act==3:return dict(events=events,answer='建议转人工复核',calls=calls)
            if act==2:break
            if act==0 or j:
                return dict(events=events,answer=labels[int((s if act==0 else q).argmax())],calls=calls)
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def respond(self,b,t,status=200):
        self.send_response(status);self.send_header('Content-Type',t+'; charset=utf-8')
        self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
    def do_GET(self):
        if self.path!='/':return self.send_error(404)
        self.respond(Path('adaptive_lab.html').read_bytes(),'text/html')
    def do_POST(self):
        host='127.0.0.1:'+str(port)
        if self.path!='/infer' or self.headers.get('Host')!=host or self.headers.get('Origin')!='http://'+host or self.headers.get('Content-Type')!='application/json':
            return self.send_error(403)
        try:
            n=int(self.headers['Content-Length'])
            if not 1<=n<8192:raise ValueError
            ans=live(json.loads(self.rfile.read(n)))
            self.respond(json.dumps(ans).encode(),'application/json')
        except Exception as e:
            print(type(e).__name__,flush=True)
            self.respond(b'{}','application/json',500)
if __name__=='__main__':
    print('http://127.0.0.1:'+str(port),flush=True)
    try:ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()
    finally:
        if proc is not None:proc.terminate()

