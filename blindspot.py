"""Prediction from the recovered program: pairs with a+b = 59 are the network's weak spot in multiplication."""
import glob, json, numpy as np
from neurons import *
for path in sorted(glob.glob("runs/mul*.npz")):
    D, P, n, name, pos, q, *_ = lift(path); Y = table("mul", n).ravel(); a, b = np.divmod(np.arange(n*n), n)
    sp = (a+1)+(b+1) == 59; N = network(P, n); G = program(q, n, pos); i = np.arange(n*n)
    top = lambda S: S[i, Y] - np.where(np.eye(n, dtype=bool)[Y], -np.inf, S).max(1)
    m = top(N); wrong = G.argmax(1) != Y; M = N.copy(); M[i, Y] = -np.inf; run2 = M.argmax(1)
    seen = np.zeros(n*n, bool); seen[D["tr"]] = 1; seen |= seen.reshape(n, n).T.ravel()
    print(path, "| program wrong", wrong.sum(), "of which a+b=59:", (wrong & sp).sum(), "| all log gaps 29:", bool(np.all((pos[G.argmax(1)]-pos[Y])[wrong] % n == 29)))
    print("  network margin: median special %.1f, others %.1f; lowest-58 margins that are special: %d of 58" % (np.median(m[sp]), np.median(m[~sp]), sp[np.argsort(m)[:58]].sum()))
    print("  same, only pairs never trained on: special %.1f (n=%d), others %.1f (n=%d)" % (np.median(m[sp&~seen]), (sp&~seen).sum(), np.median(m[~sp&~seen]), (~sp&~seen).sum()))
    print("  runner-up is the negated answer: special %.2f, others %.2f" % ((run2[sp]+1 == 59-(Y[sp]+1)).mean(), (run2[~sp]+1 == 59-(Y[~sp]+1)).mean()))
    rng = np.random.default_rng(0); e = [0, 0]
    for _ in range(20):
        o = network(P, n, rng.random(len(q["k"])) > .5).argmax(1) != Y; e[0] += o[sp].mean()/20; e[1] += o[~sp].mean()/20
    print("  error rate after deleting half the neurons: special %.3f, others %.3f" % tuple(e))
