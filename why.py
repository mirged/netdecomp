import sys, numpy as np
from sorts import load; from rules import sectors
from train2 import fwd; from tasks import scrambled, _a5, secret
for s in sys.argv[1:]:
    D, P, (ua, ub, v, m) = load(f"runs/g_a5_s{s}.npz"); print("seed", s); sectors(ua, ub, v, np.arange(3))
    # Which picture can the network do without? Remove each from the input curves and measure.
    G, mul, inv = _a5(); sc = secret("a5"); T = scrambled("a5").ravel(); a, b = np.divmod(np.arange(3600), 60); fix = np.array([sum(g[i] == i for i in range(5)) for g in G])
    out = []
    for vals, d in (([4, 0, 1, -1], 4), ([5, 1, -1, 0], 5), ([6, -2, 0, 1], 3)):
        X = np.select([fix == 5, fix == 1, fix == 2], vals[:3], vals[3])*1.; Pm = X[mul[inv[:, None], np.arange(60)[None]]]*d/60; Q = np.empty_like(Pm); Q[np.ix_(sc, sc)] = Pm
        assert np.allclose(Q@Q, Q)
        f = lambda A, B: ((np.maximum(A[a]+B[b]+m, 0) @ v.T).argmax(1) == T).mean()
        out.append((round(f(ua-Q@ua, ub-Q@ub), 3), round(f(Q@ua, Q@ub), 3)))
    print("  accuracy (without it, with only it) for five objects, six axes, 3-D rotation:", out)
