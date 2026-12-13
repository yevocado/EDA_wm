import json, sys, pyte
cast, t = sys.argv[1], float(sys.argv[2])
L = open(cast, encoding='utf-8').read().strip().split('\n')
h = json.loads(L[0]); sc = pyte.Screen(h['width'], h['height']); st = pyte.Stream(sc)
for l in L[1:]:
    e = json.loads(l)
    if e[0] <= t: st.feed(e[2])
sys.stdout.buffer.write(('\n'.join(x.rstrip() for x in sc.display if x.strip())).encode('utf-8'))
