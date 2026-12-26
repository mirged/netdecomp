"""Pull IF-THEN rules out of the weights:  bins_first(a) == bins_second(b)  <=>  answer is in SET.
Uses weights only. The true table is touched only by the lines marked CHECK."""
import sys, numpy as np
from sorts import bins, load
from train2 import fwd
from tasks import scrambled, clear, secret
def low_set(x, gap=.25):
    """The group of answers the neuron votes against: everything below the widest gap, if clearly separate."""
    o = np.argsort(x); g = np.diff(x[o]); k = g[:len(x)//2].argmax(); return np.sort(o[:k+1]) if g[k] > gap*(x.max()-x.min()) else None
def find(ua, ub, v, tol=.03, mirror=.2, gap=.25):
    out = []
    for j in range(ua.shape[1]):
        a, b = bins(ua[:, j], tol), bins(ub[:, j], tol)
        if a is None or b is None or a.max() != b.max(): continue
        k = a.max()+1; fa = np.array([ua[a == t, j].mean() for t in range(k)]); fb = np.array([ub[b == t, j].mean() for t in range(k)])
        # Mirror test: the bins must cancel pairwise, highest against lowest.
        if np.abs(fa+fb[::-1]).max() > mirror*(fa.max()-fa.min()): continue
        S = low_set(v[:, j], gap)
        if S is None: continue
        out.append((j, a, k-1-b, S))
    return out
def merge(R):
    """Combine neurons that state the same rule: same answer set (90% overlap). Bins are matched, then put to a vote."""
    G = []
    for r in R:
        for g in G:
            s = g[0][3]
            if len(np.intersect1d(s, r[3])) >= .8*max(len(s), len(r[3])): g.append(r); break
        else: G.append([r])
    out = []
    for g in G:
        n = len(g[0][1]); K = np.zeros((n, n)); 
        for _, a, b, _ in g: K += a[:, None] == b[None]          # does a's bin match b's bin?
        cnt = sum(np.isin(np.arange(n), s) for *_, s in g); out.append((K/len(g) > .5, np.flatnonzero(cnt > len(g)/2), len(g)))
    return out
def solve(rules, n):
    """For every pair, keep the answers that agree with the most rules."""
    sc = np.zeros((n, n, n))
    for M, S, _ in rules: x = np.isin(np.arange(n), S); sc += np.where(M[..., None], x, ~x)
    top = sc.max(2, keepdims=True); tie = sc == top; return tie
def run(path):
    D, P, (ua, ub, v, m) = load(path); n = len(ua); R = find(ua, ub, v); rules = merge(R); task = str(D["task"]); T = scrambled(task)
    print(f"\n=== {path}: {len(R)} neurons state a rule; {len(rules)} distinct rules; answer-set sizes {sorted(len(s) for _, s, _ in rules)}; matching pairs per rule {sorted(int(M.sum()) for M, *_ in rules)}")
    if not rules: return
    tie = solve(rules, n); w = tie/tie.sum(2, keepdims=True); i, k = np.indices((n, n))
    print(f"  rules alone, no network: expected accuracy {w[i, k, T].mean():.4f}; exactly right with no ties {((tie.sum(2) == 1) & tie[i, k, T]).mean():.4f}")   # CHECK
    good = [np.mean(M == np.isin(T, S)) for M, S, _ in rules]; print("  each rule holds on this share of all pairs: min %.3f median %.3f" % (min(good), np.median(good)))   # CHECK
    a, b = np.divmod(np.arange(n*n), n); J = np.array([r[0] for r in R]); rng = np.random.default_rng(0)
    def acc(mask): h = fwd(P, a, b)[2]*mask; h0 = fwd(P, a, b)[2].mean(0)*(1-mask); return ((h+h0) @ P["U"]).argmax(1).__eq__(T.ravel()).mean()
    only, wo = np.zeros(ua.shape[1]), np.ones(ua.shape[1]); only[J] = 1; wo[J] = 0; rnd = [rng.permutation(only) for _ in range(5)]
    print(f"  network with only its {len(J)} rule neurons {acc(only):.3f} (same number at random {np.mean([acc(r) for r in rnd]):.3f}); without them {acc(wo):.3f} (random {np.mean([acc(1-r) for r in rnd]):.3f})")
    if task == "a5": sectors(ua, ub, v, J)
def sectors(ua, ub, v, J):
    """CHECK, using the true structure: which picture of the 60 rotations does each neuron use?"""
    import itertools; from tasks import _a5; G, mul, inv = _a5(); s = secret("a5")
    fix = np.array([sum(g[i] == i for i in range(5)) for g in G]); chi = {"five objects": ({5: 4, 1: 0, 2: 1, 0: -1}, 4)}
    X4 = fix-1.; X5 = np.select([fix == 5, fix == 1, fix == 2], [5, 1, -1], 0.); X3 = np.select([fix == 5, fix == 1, fix == 2], [6, -2, 0], 1.)
    E = []
    for X, d in ((X4, 4), (X5, 5), (X3, 3)):
        Pm = X[mul[inv[:, None], np.arange(60)[None]]]*d/60                       # projector onto that picture
        E.append([np.sum((Pm @ M[s])**2, 0) for M in (ua, ub, v)])
    E = np.array(E); F = (E/E.sum(0)).mean(1); w = (np.linalg.norm(ua, axis=0)*np.linalg.norm(v, axis=0)); w /= w.sum()
    print("  signal share [five objects, six axes, 3-D rotation]:", (F @ w).round(3), "| rule neurons:", F[:, J].mean(1).round(3), "| neurons that are 90% one picture:", (F > .9).sum(1).tolist())
if __name__ == "__main__":
    for f in sys.argv[1:]: run(f)
