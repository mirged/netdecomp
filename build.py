import json, re, numpy as np
def neurons(f): return [json.loads("["+m+"]") for m in re.findall(r"^    \((.*)\),$", open(f).read(), re.M)]
H = np.load("runs/add59_wd1_s2.npz")["hist"]; H = H[H[:, 0] <= 1600]
J = json.load(open('runs/g_a5_s2.json'))
data = dict(shuf={k: J[k] for k in ('first', 'second', 'out', 'table')}, add=neurons("program_add.py"), mul=neurons("program_mul.py"), hist=[[int(r[0]), round(float(r[2]), 3), round(float(r[3]), 3)] for r in H])
assert len(data["add"]) == len(data["mul"]) == 256
open("index.html", "w").write(open("page.html").read().replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))
