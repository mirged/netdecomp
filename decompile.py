"""Weights in, program out. Searches for: an ordering of the inputs, a set of frequencies, and
a formula  score[c] = sum_k A_k * env(a-b) * cos(2 pi k (a+b-c) / n)."""
import sys, glob, numpy as np
from train import forward, table

def dlog_order(n):
    """Position of each element x+1 as a power of a generator mod n+1, if n+1 is prime."""
    q = n + 1
    if any(q % i == 0 for i in range(2, int(q**.5)+1)): return None
    for g in range(2, q):
        seq = [pow(g, i, q) for i in range(n)]
        if len(set(seq)) == n:
            pos = np.empty(n, int); pos[np.array(seq) - 1] = np.arange(n); return g, pos

def spectrum(E, pos):
    """Share of the embedding's energy at each frequency, after reordering."""
    n = len(E); X = np.empty_like(E); X[pos] = E; X = X - X.mean(0)
    f = (np.abs(np.fft.rfft(X, axis=0))**2).sum(1)
    if n % 2 == 0: f[-1] /= 2
    return f[1:] / f[1:].sum()

def keep(E, pos, ks):
    """Embedding with only the mean and the given frequencies left."""
    n = len(E); X = np.empty_like(E); X[pos] = E; F = np.fft.fft(X, axis=0)
    m = np.zeros(n, bool); m[0] = True
    for k in ks: m[k] = m[-k] = True
    return np.fft.ifft(F * m[:, None], axis=0).real[pos].astype(E.dtype)

def features(n, pos, ks, env):
    a, b = np.divmod(np.arange(n*n), n); ga, gb = pos[a], pos[b]; out = []
    for k in ks:
        w = 2*np.pi*k/n; f = np.cos(w*((ga+gb)[:, None] - pos[None, :]))
        out.append(f * env(w*(ga-gb)/2)[:, None])
    return np.array(out)

ENV = {"clock": lambda t: np.ones_like(t), "|cos|": lambda t: np.abs(np.cos(t)), "cos^2": lambda t: np.cos(t)**2}
ctr = lambda M: M - M.mean(1, keepdims=True)
r2 = lambda y, f: 1 - ((y-f)**2).sum() / ((y-y.mean())**2).sum()

def run(path):
    D = np.load(path); P = {k: D[k] for k in "EWcU"}; n = len(P["E"]); op = str(D["op"])
    Y = table(op, n).ravel(); a, b = np.divmod(np.arange(n*n), n)
    net = ctr(forward(P, a, b)[3].astype(float))
    orders = {"plain": np.arange(n)}
    if (d := dlog_order(n)): orders[f"powers of {d[0]} mod {n+1}"] = d[1]
    # The right ordering is the one whose spectrum is most concentrated.
    S = {k: spectrum(P["E"], v) for k, v in orders.items()}
    conc = {k: np.sort(s)[::-1][:6].sum() for k, s in S.items()}; best = max(conc, key=conc.get); pos, s = orders[best], S[best]
    ks = [int(k)+1 for k in np.argsort(-s) if s[k] > 0.03][:10]
    print(f"\n=== {path}\nnetwork accuracy on all {n*n} inputs: {(net.argmax(1)==Y).mean():.4f}")
    print("energy in top 6 frequencies:", {k: round(float(v), 3) for k, v in conc.items()}, "| random would be about", round(6/len(s)*1.3, 2))
    print("ordering:", best, "| key frequencies:", {k: round(float(s[k-1]), 3) for k in ks}, "sum", round(float(sum(s[k-1] for k in ks)), 3))
    if not ks: print("no program found"); return
    tr = np.random.default_rng(0).permutation(n*n)[:n*n//2]; te = np.setdiff1d(np.arange(n*n), tr); fits = {}
    for name, env in ENV.items():
        F = features(n, pos, ks, env); A = np.linalg.lstsq(F[:, tr].reshape(len(ks), -1).T, net[tr].ravel(), rcond=None)[0]
        G = np.tensordot(A, F, 1); fits[name] = (r2(net[te], ctr(G)[te]), (G.argmax(1)==Y).mean(), (G.argmax(1)==net.argmax(1)).mean(), A)
        print(f"  {name:6} explains {fits[name][0]:.3f} of the scores on held-out inputs; program right {fits[name][1]:.4f}; same answer as network {fits[name][2]:.4f}")
    # Causal test: which frequencies does the network actually need?
    acc = lambda E: (forward({**P, "E": E}, a, b)[3].argmax(1) == Y).mean()
    rest = [k for k in range(1, n//2+1) if k not in ks]
    print(f"  only key freqs kept: {acc(keep(P['E'], pos, ks)):.3f} | key freqs removed: {acc(keep(P['E'], pos, rest)):.3f}")
    # Mistake test: damage the network and see if the damaged program makes the same errors.
    nm = max(fits, key=lambda k: fits[k][0]); A = fits[nm][3]; F = features(n, pos, ks, ENV[nm]); rows = []
    for i in range(len(ks)):
        for mode, sub in (("only", [i]), ("without", [j for j in range(len(ks)) if j != i])):
            if not sub: continue
            o = forward({**P, "E": keep(P["E"], pos, [ks[j] for j in sub])}, a, b)[3].argmax(1); g = np.tensordot(A[sub], F[sub], 1).argmax(1)
            bad = o != Y; rows.append((mode, ks[i], (o==Y).mean(), (g==Y).mean(), (o==g)[bad].mean() if bad.any() else np.nan, bad.sum()))
    for m, k, x, y, z, c in rows: print(f"  {m:7} freq {k:2}: network {x:.3f} program {y:.3f} | same wrong answer on {z:.2f} of {c} mistakes (chance {1/(n-1):.3f})")

if __name__ == "__main__":
    for f in sys.argv[1:] or sorted(glob.glob("runs/*.npz")): run(f)
