"""Neuron-level decompiler. Every neuron j becomes one line with five numbers read from the weights
(nothing is fitted to the network's outputs):
  h_j = relu(m_j + A_j*(cos(w_j*a + f_j) + cos(w_j*b + f_j)));  score[c] += B_j*cos(w_j*c + g_j)*h_j"""
import sys, glob, numpy as np
from train import forward, table
from decompile import dlog_order, spectrum, r2, ctr

def lift(path):
    D = np.load(path); P = {k: D[k].astype(float) for k in "EWcU"}; n = len(P["E"]); orders = {"a": np.arange(n)}
    if (d := dlog_order(n)): orders[f"log_{d[0]}(a) mod {n+1}"] = d[1]
    name = max(orders, key=lambda k: np.sort(spectrum(P["E"], orders[k]))[-6:].sum()); pos = orders[name]
    inv = np.argsort(pos); u = (P["E"] @ P["W"])[inv]; v = P["U"].T[inv]            # curves over ordered a and c
    v = v - v.mean(0); Fu, Fv = np.fft.rfft(u, axis=0), np.fft.rfft(v, axis=0)
    amp = np.full(n//2+1, 2/n); amp[0] = 1/n
    if n % 2 == 0: amp[-1] = 1/n
    # One frequency per neuron: the one carrying the most input times output signal.
    k = 1 + np.argmax(np.abs(Fu[1:]) * np.abs(Fv[1:]), 0); j = np.arange(len(k))
    pur = lambda F: (np.abs(F[k, j])**2 / (np.abs(F[1:])**2).sum(0))
    prog = dict(k=k, A=np.abs(Fu[k, j])*amp[k], f=np.angle(Fu[k, j]), m=P["c"] + 2*u.mean(0), B=np.abs(Fv[k, j])*amp[k], g=np.angle(Fv[k, j]))
    return D, P, n, name, pos, prog, pur(Fu), pur(Fv)

def program(q, n, pos, mask=None):
    w = 2*np.pi*q["k"]/n; x = np.cos(np.outer(np.arange(n), w) + q["f"])[pos] * q["A"]
    a, b = np.divmod(np.arange(n*n), n); h = np.maximum(q["m"] + x[a] + x[b], 0)
    if mask is not None: h = h * mask
    return h @ (np.cos(np.outer(np.arange(n), w) + q["g"])[pos] * q["B"]).T

def network(P, n, mask=None):
    a, b = np.divmod(np.arange(n*n), n); h = forward(P, a, b)[2]
    return (h if mask is None else h*mask) @ P["U"]

def run(path):
    D, P, n, name, pos, q, pu, pv = lift(path); Y = table(str(D["op"]), n).ravel(); N, G = network(P, n), program(q, n, pos)
    I = q["A"]*q["B"]; I = I/I.sum(); ks = [int(k) for k in np.argsort(-np.bincount(q["k"], I, n)) if (q["k"] == k).any()]
    share = np.bincount(q["k"], I, n); live = I > 0.05/len(I)
    print(f"\n=== {path}  (step {int(D['hist'][-1,0])})\nordering {name}; live neurons {live.sum()}/{len(I)}; one-wave purity in {np.average(pu,weights=I):.3f} out {np.average(pv,weights=I):.3f}")
    print("signal by frequency:", {k: round(float(share[k]), 2) for k in ks[:10] if share[k] > .01})
    d = np.angle(np.exp(1j*(q["g"] - 2*q["f"]))); print(f"output phase vs twice input phase: weighted mean |difference| {np.average(np.abs(d), weights=I):.3f} rad (random would be 1.571)")
    print(f"network right {(N.argmax(1)==Y).mean():.4f} | program right {(G.argmax(1)==Y).mean():.4f} | same answer {(G.argmax(1)==N.argmax(1)).mean():.4f} | explains {r2(ctr(N), ctr(G)):.3f} of scores")
    rng = np.random.default_rng(0); out = []
    for label, masks in (("delete random 60% of neurons", [rng.random(len(I)) > .6 for _ in range(8)]), ("delete random 80%", [rng.random(len(I)) > .8 for _ in range(8)]),
                         ("keep one frequency", [q["k"] == k for k in ks[:5]]), ("delete one frequency", [q["k"] != k for k in ks[:5]])):
        t = [0, 0, 0, 0, 0]
        for m in masks:
            o, g = network(P, n, m).argmax(1), program(q, n, pos, m).argmax(1); bad = o != Y
            t = [x+y for x, y in zip(t, (len(o), (~bad).sum(), (g==Y).sum(), bad.sum(), (o==g)[bad].sum()))]
        print(f"  {label:29} network {t[1]/t[0]:.3f} program {t[2]/t[0]:.3f} | same wrong answer {t[4]/max(t[3],1):.3f} of {t[3]} (chance {1/(n-1):.3f})")

if __name__ == "__main__":
    for f in sys.argv[1:] or sorted(glob.glob("runs/*.npz")): run(f)
