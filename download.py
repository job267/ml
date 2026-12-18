from pathlib import Path
import concurrent.futures,urllib.request, json,hashlib
files={'train':'1-xwmTxDAZXlt3YhPBgQWETzw_yM5Xui2','val':'1JLW5iRUjdFz1BUGypyGHAm6vEkMI20sS','test':'1xpHJWJd5kLnq9tKqzqE-928FgYEryka1'}
def fetch(split):
    p=Path('raw')/(split+'.json')
    p.parent.mkdir(exist_ok=True)
    for url in ['https://drive.usercontent.google.com/download?export=download&confirm=t&id=', 'https://drive.google.com/uc?export=download&id=']:
        try:
            data=p.read_bytes() if p.exists() else urllib.request.urlopen(url+files[split],timeout=100).read()
            rows=json.loads(data)
            print(split,len(rows),hashlib.sha256(data).hexdigest(),flush=True)
            assert 'QA' in rows[0]
            p.write_bytes(data)
            return
        except Exception as e: print(split,e,flush=True)
    raise ValueError(split)
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    list(pool.map(fetch,files))
