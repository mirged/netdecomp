"""Train a tiny network on (a+b) mod p, from scratch in NumPy.
logits = U relu(W (E[a] + E[b]) + c)"""
import sys, time, numpy as np

def init(p, d, h, rng, dt=np.float32):
    return {"E": rng.normal(0, 1/np.sqrt(d), (p, d)).astype(dt), "W": rng.normal(0, 1/np.sqrt(d), (d, h)).astype(dt),
            "c": np.zeros(h, dt), "U": rng.normal(0, 1/np.sqrt(h), (h, p)).astype(dt)}

def forward(P, a, b):
    x = P["E"][a] + P["E"][b]
    z = x @ P["W"] + P["c"]
    r = np.maximum(z, 0)
    return x, z, r, r @ P["U"]

def loss_grad(P, a, b, y):
    n = len(a); x, z, r, o = forward(P, a, b)
    o = o - o.max(1, keepdims=True); q = np.exp(o); q /= q.sum(1, keepdims=True)
    L = -np.log(q[np.arange(n), y] + 1e-30).mean()
    q[np.arange(n), y] -= 1; q /= n
    gz = (q @ P["U"].T) * (z > 0); gx = gz @ P["W"].T
    gE = np.zeros_like(P["E"]); np.add.at(gE, a, gx); np.add.at(gE, b, gx)
    return L, {"E": gE, "W": x.T @ gz, "c": gz.sum(0), "U": r.T @ q}

def check():
    rng = np.random.default_rng(0); P = init(7, 5, 11, rng, np.float64)
    a, b = rng.integers(0, 7, (2, 20)); y = (a + b) % 7
    _, G = loss_grad(P, a, b, y); worst = 0
    for k in P:
        for _ in range(10):
            i = tuple(rng.integers(0, s) for s in P[k].shape); o = P[k][i]; e = 1e-6
            P[k][i] = o+e; u = loss_grad(P, a, b, y)[0]; P[k][i] = o-e; v = loss_grad(P, a, b, y)[0]; P[k][i] = o
            worst = max(worst, abs((u-v)/(2*e) - G[k][i]))
    print("gradient check, worst error", worst); assert worst < 1e-6

def table(op, p):
    """Answer table. add: a+b mod p. mul: (a+1)*(b+1) mod p+1, on nonzero residues. rand: symmetric noise."""
    i, j = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    if op == "add": return (i + j) % p
    if op == "mul": return (i+1)*(j+1) % (p+1) - 1
    T = np.random.default_rng(123).integers(0, p, (p, p)); return np.where(i <= j, T, T.T)

def unseen(tr, p):
    """Pairs trained in neither order."""
    m = np.zeros((p, p), bool); m.ravel()[tr] = True
    return np.flatnonzero(~(m | m.T).ravel())

def main(seed, op="add", p=59, d=64, h=256, frac=0.4, wd=1.0, lr=2e-3, steps=40000, budget=75, extra=3000, tag=""):
    rng = np.random.default_rng(seed); P = init(p, d, h, rng)
    A, B = [v.ravel() for v in np.meshgrid(np.arange(p), np.arange(p), indexing="ij")]; Y = table(op, p).ravel()
    perm = rng.permutation(p*p); n = int(frac*p*p); tr, te = perm[:n], unseen(perm[:n], p)
    M = {k: np.zeros_like(v) for k, v in P.items()}; V = {k: np.zeros_like(v) for k, v in P.items()}
    hist = []; t0 = time.time(); done = None
    for s in range(1, steps+1):
        L, G = loss_grad(P, A[tr], B[tr], Y[tr])
        for k in P:
            M[k] = .9*M[k] + .1*G[k]; V[k] = .98*V[k] + .02*G[k]**2
            P[k] -= lr*(M[k]/(1-.9**s) / (np.sqrt(V[k]/(1-.98**s)) + 1e-8) + wd*P[k]*(k != "c"))
        if s % 50 == 0 or s == 1:
            acc = [(forward(P, A[i], B[i])[3].argmax(1) == Y[i]).mean() for i in (tr, te)]
            hist.append((s, L, *acc))
            if acc[1] == 1 and done is None: done = s
            if done and s >= done + extra: break
        if time.time() - t0 > budget: break
    np.savez(f"runs/{op}{p}_wd{wd:g}_s{seed}{tag}.npz", op=op, hist=np.array(hist), tr=tr, p=p, **P)
    H = np.array(hist); pick = lambda c: next((int(r[0]) for r in H if r[c] >= .99), None)
    print(f"{op} p={p} wd={wd:g} seed {seed}: unseen pairs {len(te)}, steps {s} time {time.time()-t0:.0f}s loss {L:.2e} | train>=99% at {pick(2)}, test>=99% at {pick(3)}, final test {H[-1,3]:.4f}")
    print("   test acc curve:", [f"{int(r[0])}:{r[3]:.2f}" for r in H[::max(1, len(H)//14)]], flush=True)

if __name__ == "__main__":
    check() if sys.argv[1] == "check" else main(int(sys.argv[1]), **{k: v if v.isalpha() else float(v) if "." in v else int(v)
        for k, v in (a.split("=") for a in sys.argv[2:])})
