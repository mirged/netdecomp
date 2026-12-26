"""Hypothesis-free decompiler. Finds teams of neurons that share a small space, then reports the figure that the
inputs form in each team's space. Knows nothing about waves, groups or the task."""
import sys, glob, numpy as np
from train2 import fwd
def curves(P):
    """Every neuron as three curves: over first input, second input, answer. Constant parts go to the bias."""
    ua, ub, v = P["Ea"] @ P["W"], P["Eb"] @ P["W"], P["U"].T
    ma, mb = ua.mean(0), ub.mean(0); return ua-ma, ub-mb, v-v.mean(1, keepdims=True) - (v-v.mean(1, keepdims=True)).mean(0), P["c"]+ma+mb
def teams(ua, thresh=.5):
    """Group neurons by whether each one's curve is explained by its nearest neighbours' small subspace."""
    X = ua/np.linalg.norm(ua, axis=0); live = np.linalg.norm(ua, axis=0) > .2*np.median(np.linalg.norm(ua, axis=0)); idx = np.flatnonzero(live); left = list(idx); out = []
    while len(left) > 3:
        Z = X[:, left]; C = np.abs(Z.T @ Z); best = None
        # Grow a subspace from each seed and keep whichever captures the most neurons per dimension.
        for s in np.argsort(-(C**2).sum(0))[:12]:
            mem = np.argsort(-C[s])[:4]
            for d in range(1, 8):
                U = np.linalg.svd(Z[:, mem], full_matrices=False)[0][:, :d]
                for _ in range(6):
                    fit = ((U.T @ Z)**2).sum(0); m2 = np.flatnonzero(fit > .8)
                    if len(m2) < d+1: break
                    U = np.linalg.svd(Z[:, m2], full_matrices=False)[0][:, :d]; mem = m2
                fit = ((U.T @ Z)**2).sum(0); m2 = np.flatnonzero(fit > .8)
                if len(m2) >= max(4, 2*d):
                    # A true d-dim team has all d directions well used.
                    sv = np.linalg.svd(Z[:, m2], compute_uv=False)[:d]; bal = sv[-1]**2/(sv**2).mean(); sc = len(m2)*bal/d**.3
                    if best is None or sc > best[0]: best = (sc, d, [left[i] for i in m2], U)
        if best is None: break
        out.append(best[1:]); left = [i for i in left if i not in set(best[2])]
    return out, len(idx), left
def figure(U):
    """How many distinct points do the inputs form, and is it regular (every point sees the same distances)?"""
    Q = U*np.sqrt(len(U)); D = np.linalg.norm(Q[:, None]-Q[None], axis=2); srt = np.sort(D[~np.eye(len(D), dtype=bool)]); scale = np.median(D)
    lab = -np.ones(len(D), int); k = 0
    for i in range(len(D)):
        if lab[i] < 0: lab[(D[i] < .3*scale) & (lab < 0)] = k; k += 1
    r = np.linalg.norm(Q, axis=1); return k, np.bincount(lab), r.std()/r.mean(), lab
def run(path):
    D = np.load(path); P = {k: D[k].astype(float) for k in ("Ea", "Eb", "W", "c", "U")}; ua, ub, v, m = curves(P); T, nl, left = teams(ua); n = len(ua)
    print(f"\n=== {path}: {n} symbols, {nl} live neurons, {len(T)} teams, {len(left)} loners; unseen accuracy {D['hist'][-1,2]:.3f}")
    for d, mem, U in T:
        def inside(M): V = np.linalg.svd(M[:, mem], full_matrices=False)[0][:, :d]; return V, ((V.T @ M[:, mem])**2).sum()/(M[:, mem]**2).sum()
        (Ub, fb), (Uv, fv) = inside(ub), inside(v); s = [figure(x) for x in (U, Ub, Uv)]
        print(f"  {len(mem):3} neurons, {d}-dimensional | second input fits {fb:.2f}, answer fits {fv:.2f} | distinct points {[x[0] for x in s]} group sizes {sorted(set(s[0][1]))} radius spread {[round(x[2], 2) for x in s]}")
if __name__ == "__main__":
    for f in sys.argv[1:] or sorted(glob.glob("runs/g_*.npz")): run(f)
