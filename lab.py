from adaptive import *
d=load('episodes')['test'];r=load('adaptive_results')
_,_,P=setup(d,r['temps'])
blob=dict(**r,budget=load("budget"),P=np.array(P).round(7).tolist(),cost=scenarios,labels=load('labels'),y=d['y'],extra=d['extra'])
panel=Path('chat_panel.js').read_text(encoding='utf8').replace('__LEARNED__',json.dumps(dict(metrics=load('clarify_metrics'),samples=load('clarify_samples')),ensure_ascii=False).replace('<',r'\u003c'))
html=Path('lab_with_ask.html').read_text(encoding='utf8').replace('__LABDATA__',json.dumps(blob,ensure_ascii=False,separators=(',',':'))).replace('__CHAT__',panel)
html=html.replace('__IG__',Path('ig_panel.js').read_text(encoding='utf8').replace('__IGDATA__',json.dumps(dict(stats=load('ig_summary'),demo=load('ig_demo')),ensure_ascii=False).replace('<',r'\u003c')))
Path('adaptive_lab.html').write_text(html,encoding='utf8')
_,k=np.unique(d['sid'],return_inverse=True)
idx=np.random.default_rng(42).integers(0,k.max()+1,(10000,k.max()+1))
def ci(x):
    return np.quantile(np.bincount(k,weights=x)[idx].sum(1)/np.bincount(k)[idx].sum(1),[.025,.975]).tolist()
audit={}
for name,group in r['runs'].items():
    audit[name]={}
    for key,row in group.items():
        det=row['detail'];s=row['stats'][0]
        q,a,h=scenarios[name]
        assert np.allclose(np.array(det['wrong'])+q*np.array(det['calls'])+a*np.array(det['ask'])+h*np.array(det['human']),det['loss'])
        assert s['calls']==s['pre']+s['post']
        assert all(not b or a for a,b in zip(det['ask'],det['post']))
        v=np.array([list(z.values()) for z in row['stats']])
        means={kk:np.mean([x[kk] for x in row['stats']]) for kk in s}
        base=group['svm']['detail']
        audit[name][key]=dict(mean=means,sd=float(np.std([x['cost'] for x in row['stats']])),
             versus_svm=ci(np.subtract(det['loss'],base['loss'])),versus_rule=ci(np.subtract(det['loss'],group['rule']['detail']['loss'])),
             gained=int(np.sum(np.array(det['ask'])&np.array(d['extra']))))
    print(name,[(kk,round(row['mean']['cost'],4),round(row['mean']['ask'],1),round(row['mean']['calls'],1),round(row['mean']['human'],1)) for kk,row in audit[name].items() if kk in ['rule','rl','noAsk','noQ','raw']])
    print('seed0',group['rl']['stats'][0],group['rule']['stats'][0])
save('adaptive_audit',audit)

