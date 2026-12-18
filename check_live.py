import urllib.request,json
base='http://127.0.0.1:8757'
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
print(opener.open(base+'/',timeout=15).status,flush=True)
for scene,mode,text,reply in [('auto','rule','已经取消了还没收到钱',''),('auto','rule','已经取消了还没收到钱','我想知道退款多久能到账'),('cheap','rl','怎么还没到',''),('busy','qwen','发票开错名字怎么办','')]:
    d=dict(scene=scene,mode=mode,text=text,reply=reply)
    req=urllib.request.Request(base+'/infer',data=json.dumps(d).encode(),headers={'Content-Type':'application/json','Origin':base})
    print(json.load(opener.open(req,timeout=160)),flush=True)
