"""Like train.py, but the two inputs have separate embeddings, so order can matter."""
import sys, time, numpy as np
from tasks import scrambled
def fwd(P, a, b):
    x = P["Ea"][a] + P["Eb"][b]; z = x @ P["W"] + P["c"]; r = np.maximum(z, 0); return x, z, r, r @ P["U"]
def grad(P, a, b, y):
    n = len(a); x, z, r, o = fwd(P, a, b); o = o - o.max(1, keepdims=True); q = np.exp(o); q /= q.sum(1, keepdims=True)
    L = -np.log(q[np.arange(n), y] + 1e-30).mean(); q[np.arange(n), y] -= 1; q /= n
    gz = (q @ P["U"].T) * (z > 0); gx = gz @ P["W"].T; ga, gb = np.zeros_like(P["Ea"]), np.zeros_like(P["Eb"])
    np.add.at(ga, a, gx); np.add.at(gb, b, gx); return L, dict(Ea=ga, Eb=gb, W=x.T @ gz, c=gz.sum(0), U=r.T @ q)
def init(n, d, h, rng, dt=np.float32):
    f = lambda s, *z: rng.normal(0, s, z).astype(dt)
    return dict(Ea=f(d**-.5, n, d), Eb=f(d**-.5, n, d), W=f(d**-.5, d, h), c=np.zeros(h, dt), U=f(h**-.5, h, n))
def check():
    rng = np.random.default_rng(0); P = init(7, 5, 9, rng, np.float64); a, b, y = rng.integers(0, 7, (3, 20)); G = grad(P, a, b, y)[1]; w = 0
    for k in P:
        for _ in range(8):
            i = tuple(rng.integers(0, s) for s in P[k].shape); o = P[k][i]; P[k][i] = o+1e-6; u = grad(P, a, b, y)[0]; P[k][i] = o-1e-6; v = grad(P, a, b, y)[0]; P[k][i] = o; w = max(w, abs((u-v)/2e-6-G[k][i]))
    assert w < 1e-6; print("gradients ok", w)
def main(task, seed=1, d=64, h=256, frac=.5, wd=1.0, lr=2e-3, budget=50, extra=1500):
    T = scrambled(task); n = len(T); rng = np.random.default_rng(seed); P = init(n, d, h, rng); A, B = np.divmod(np.arange(n*n), n); Y = T.ravel()
    pm = rng.permutation(n*n); tr, te = pm[:int(frac*n*n)], pm[int(frac*n*n):]
    # If the table is symmetric, swapped pairs are not really unseen.
    if (T == T.T).all(): seen = np.zeros((n, n), bool); seen.ravel()[tr] = 1; te = np.flatnonzero(~(seen | seen.T).ravel())
    M = {k: np.zeros_like(v) for k, v in P.items()}; V = {k: np.zeros_like(v) for k, v in P.items()}; H = []; t0 = time.time(); s = 0; done = 0
    while time.time()-t0 < budget and not (done and s >= done+extra):
        s += 1; L, G = grad(P, A[tr], B[tr], Y[tr])
        for k in P:
            M[k] = .9*M[k]+.1*G[k]; V[k] = .98*V[k]+.02*G[k]**2; P[k] -= lr*(M[k]/(1-.9**s)/(np.sqrt(V[k]/(1-.98**s))+1e-8)+wd*P[k]*(k != "c"))
        if s % 50 == 0:
            H.append((s, *[(fwd(P, A[i], B[i])[3].argmax(1) == Y[i]).mean() for i in (tr, te)])); done = done or (s if H[-1][2] == 1 else 0)
    np.savez(f"runs/g_{task}_s{seed}.npz", tr=tr, te=te, hist=np.array(H), task=task, **P)
    print(f"{task:6} s{seed} steps {s} unseen {len(te)} (a constant guess gets {np.bincount(Y).max()/len(Y):.3f})", [f"{r[0]}:{r[1]:.2f}/{r[2]:.2f}" for r in H[::max(1, len(H)//9)]+H[-1:]], flush=True)
if __name__ == "__main__":
    check() if sys.argv[1] == "check" else main(sys.argv[1], **{k: float(v) if "." in v else int(v) for k, v in (x.split("=") for x in sys.argv[2:])})
