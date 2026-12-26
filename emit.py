"""Writes the recovered program as plain Python with no NumPy and no network."""
import sys, numpy as np
from neurons import lift
path, out = sys.argv[1:]; D, P, n, name, pos, q, *_ = lift(path); mul = str(D["op"]) == "mul"
rows = sorted((int(k), round(float(m), 4), round(float(A), 4), round(float(f), 3), round(float(B), 4), round(float(g), 3)) for k, m, A, f, B, g in zip(*(q[x] for x in "kmAfBg")))
L = [f'"""Recovered from the weights of {path}. No network is used here."""', "from math import cos, pi", f"N = {n}"]
if mul: L += ["# The network sorted its inputs by this logarithm: LOG[x] = i where 2**i % 59 == x", "LOG = {pow(2, i, 59): i for i in range(58)}"]
L += ["# wave, bias, input size, input phase, output size, output phase", "NEURONS = ["] + [f"    {r}," for r in rows] + ["]", ""]
L += ["def answer(a, b):"] + (["    a, b = LOG[a], LOG[b]        # multiplying becomes adding"] if mul else []) + [
 "    score = [0.0] * N", "    for k, m, A, f, B, g in NEURONS:", "        w = 2 * pi * k / N", "        h = max(0.0, m + A * (cos(w*a + f) + cos(w*b + f)))",
 "        if h:", "            for c in range(N): score[c] += B * h * cos(w*c + g)", "    c = score.index(max(score))", "    return " + ("pow(2, c, 59)" if mul else "c"), "",
 'if __name__ == "__main__":', "    R = range(%s)" % ("1, 59" if mul else "N"), "    ok = sum(answer(a, b) == %s for a in R for b in R)" % ("a * b % 59" if mul else "(a + b) % N"),
 '    print(f"{ok} of {len(R)**2} correct")']
open(out, "w").write("\n".join(L) + "\n")
