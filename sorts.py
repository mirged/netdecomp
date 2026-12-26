"""Per neuron: does it sort the symbols into a few bins? Exact 1-D clustering, smallest number of bins that fits."""
import sys, numpy as np
from collections import Counter
from shapes import curves
def bins(x, tol=.015, kmax=6):
    """Smallest k whose best split into k bins leaves under tol of the variance. Returns labels or None."""
    o = np.argsort(x); y = x[o]; n = len(y); c1, c2 = np.r_[0, y.cumsum()], np.r_[0, (y*y).cumsum()]
    cost = lambda i, j: c2[j]-c2[i]-(c1[j]-c1[i])**2/np.maximum(j-i, 1); tot = cost(0, n); I = np.arange(n+1)
    E = np.array([cost(0, j) if j else 0 for j in I]); back = []
    for k in range(2, kmax+1):
        N, b = np.full(n+1, np.inf), np.zeros(n+1, int); N[0] = 0
        for j in range(1, n+1): v = E[:j]+cost(I[:j], j); b[j] = v.argmin(); N[j] = v.min()
        E = N; back.append(b)
        if E[n] < tol*tot:
            lab = np.empty(n, int); j = n
            for t in range(k-1, 0, -1): i = back[t-1][j]; lab[o[i:j]] = t; j = i
            lab[o[:j]] = 0; return lab
def key(l): m = {}; return tuple(m.setdefault(v, len(m)) for v in l)
def load(path): D = np.load(path); P = {k: D[k].astype(float) for k in ("Ea", "Eb", "W", "c", "U")}; return D, P, curves(P)
if __name__ == "__main__":
    for path in sys.argv[1:]:
        D, P, (ua, ub, v, m) = load(path); print("\n", path)
        for nm, M in (("first", ua), ("second", ub), ("answer", v)):
            L = [bins(M[:, j]) for j in range(M.shape[1])]; sz = Counter(tuple(sorted(np.bincount(l))) for l in L if l is not None); C = Counter(key(l) for l in L if l is not None)
            print(f"  {nm}: {sum(l is not None for l in L)}/{len(L)} neurons sort cleanly; sizes {sz.most_common(6)}; distinct sorts repeated 3+ times: {[(max(k)+1, c) for k, c in C.most_common(14) if c > 2]}")
        J = [j for j in range(ua.shape[1]) if (a := bins(ua[:, j])) is not None and (b := bins(ub[:, j])) is not None and max(a) == max(b) == 4]
        for j in J[:4]:
            a, b, c = bins(ua[:, j]), bins(ub[:, j]), bins(v[:, j], .08); f = lambda l, M: [round(float(M[l == k, j].mean()), 2) for k in range(max(l)+1)]
            print("  neuron", j, "bias", round(m[j], 2), "first bins", f(a, ua), "second bins", f(b, ub), "answer", None if c is None else (np.bincount(c).tolist(), f(c, v)))
