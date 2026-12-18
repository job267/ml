import train as m
import json,sys
m.restore(sys.argv[1])
z=m.logits([(sys.stdin.read(),0,0)])[:,m.codes]
print(json.dumps(z[0].tolist()))
