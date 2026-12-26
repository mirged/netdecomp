"""How many waves per neuron does a faithful program need? And where does the one-wave program go wrong?"""
import sys, numpy as np
from neurons import *
def waves(M, pos, t):
    """Keep the t strongest waves of each column (plus the mean)."""
    inv = np.argsort(pos); F = np.fft.rfft(M[inv], axis=0); pw = np.abs(F); pw[0] = np.inf
    cut = np.sort(pw, 0)[::-1][t]; F[pw < cut] = 0
    return np.fft.irfft(F, len(M), axis=0)[pos]
for path in sys.argv[1:]:
    D, P, n, name, pos, q, *_ = lift(path); Y = table(str(D["op"]), n).ravel(); a, b = np.divmod(np.arange(n*n), n)
    u, v = P["E"] @ P["W"], P["U"].T; rng = np.random.default_rng(0); masks = [rng.random(len(q["k"])) > .8 for _ in range(6)]
    print("\n", path)
    N = network(P, n); G1 = program(q, n, pos).argmax(1)
    w = np.flatnonzero(G1 != Y); print("one-wave program wrong on", len(w), "inputs:", [(int(a[i])+1, int(b[i])+1, "said", int(G1[i])+1, "want", int(Y[i])+1, "log gap", int((pos[G1[i]]-pos[Y[i]]) % n)) for i in w[:5]])
    for t in (1, 2, 3, 5, 8):
        ut, vt = waves(u, pos, t), waves(v, pos, t); h = np.maximum(ut[a]+ut[b]+P["c"], 0); hit = tot = 0
        G = h @ vt.T
        for m in masks:
            o = network(P, n, m).argmax(1); g = ((h*m) @ vt.T).argmax(1); bad = o != Y; hit += (o == g)[bad].sum(); tot += bad.sum()
        print(f"  {t} waves: explains {r2(ctr(N), ctr(G)):.3f}, right {(G.argmax(1)==Y).mean():.4f}, same wrong answer after deleting 80%: {hit/tot:.3f}")
