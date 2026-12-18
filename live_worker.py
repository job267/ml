import train as m,json,sys
m.restore('hybrid')
for line in sys.stdin:
    text=json.loads(line)
    z=m.logits([(text,0,0)])[:,m.codes]
    print('SCORES '+json.dumps(z[0].tolist()),flush=True)
