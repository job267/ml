from ask_eval import *
def budget():
    info=json.loads(Path('clarify_metrics.json').read_bytes())
    audit=json.loads(Path('clarify_audit.json').read_bytes())
    chosen=[];limits=[]
    for i,split in enumerate(['val','test']):
        x=read('clarify_'+split)
        g=np.array(['\n' in r[0] for r in x])
        y=np.array([bool(r[1]) for r in x])
        z=np.array(audit['scores']['joint'][i])
        if split=='val':
            for j in [0,1]:
                m=g==j
                p,r,t=precision_recall_curve(y[m],z[m])
                f=(2*p*r/(p+r+1e-10))[:-1]
                limits.append(float(t[max((k for k in range(len(t)) if (z[m]>=t[k]).mean()<=.25),key=lambda k:f[k])]))
        pred=z>=np.where(g,limits[1],limits[0])
        audit[split+'_history']=g.astype(int).tolist()
        print(split,limits,pred.sum(),confusion_matrix(y,pred))
    info['timing']['limit']=dict(threshold=limits,f1=f1_score(y,pred),precision=precision_score(y,pred),
        recall=recall_score(y,pred),matrix=confusion_matrix(y,pred).tolist())
    if Path('raw/ranked.json').exists():
        opts=read('ranked');ref=[r[1] for r in x if r[1]]
        assert len(opts)==len(ref)
        audit['overlap']['ranked']=[overlap(a,b) for a,b in zip(opts,ref)]
        train={norm(r[1]) for r in read('clarify_train') if r[1]}
        info['ranked']=dict(n=sum(bool(q) for q in opts),distinct=len({norm(q) for q in opts if q}),copied=sum(norm(q) in train for q in opts if q),overlap=np.mean(audit['overlap']['ranked']))
        print(info['ranked'])
    save('clarify_metrics',info);save('clarify_audit',audit)
if __name__=='__main__':budget()
