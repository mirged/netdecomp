"""Operation tables on n symbols. Names are scrambled by a secret permutation; the decompiler never sees it."""
import itertools, numpy as np
def _a5():
    G = [p for p in itertools.permutations(range(5)) if sum(p[i] > p[j] for i in range(5) for j in range(i+1, 5)) % 2 == 0]
    ix = {g: i for i, g in enumerate(G)}; mul = np.array([[ix[tuple(g[h[i]] for i in range(5))] for h in G] for g in G])
    return G, mul, np.argmax(mul == ix[tuple(range(5))], 1)
def clear(name):
    r = np.arange
    if name == "xor": return r(64)[:, None] ^ r(64)[None]
    if name == "add60": return (r(60)[:, None] + r(60)[None]) % 60
    if name == "quad": a, b = r(59)[:, None], r(59)[None]; return (a*a + a*b + b*b) % 59
    if name == "max": return np.maximum(r(60)[:, None], r(60)[None])
    G, m, inv = _a5()
    if name == "a5": return m
    if name == "conj": return np.array([[m[m[g, h], inv[g]] for h in r(60)] for g in r(60)])
    raise KeyError(name)
def secret(name): n = len(clear(name)); return np.random.default_rng(sum(map(ord, name))).permutation(n)
def scrambled(name):
    T, s = clear(name), secret(name); S = np.empty_like(T); S[np.ix_(s, s)] = s[T]; return S
