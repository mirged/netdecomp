"""From consistent rules to a program: every symbol gets a code word, and the operation becomes composing code words.
Weights only, except lines marked CHECK."""
import sys, json, numpy as np
from itertools import permutations, combinations
from sorts import load
from rules import find, merge, solve
from tasks import scrambled
def relabel(x, ref):
    """Rename x's bins to match ref; returns agreement and the renamed bins."""
    k = max(x.max(), ref.max())+1; C = np.zeros((k, k), int); np.add.at(C, (x, ref), 1); p = max(permutations(range(k)), key=lambda p: sum(C[i, p[i]] for i in range(k))); y = np.array(p)[x]; return (y == ref).mean(), y
def pool(L):
    """Distinct sorts among many noisy copies, by vote."""
    G = []
    for t, x in enumerate(L):
        for g in G:
            s, y = relabel(x, g[0][1])
            if s > .8: g.append((t, y)); break
        else: G.append([(t, x)])
    cen = [np.array([np.bincount(c).argmax() for c in np.array([y for _, y in g]).T]) for g in G]; return cen, {t: i for i, g in enumerate(G) for t, _ in g}
def run(path, quiet=False):
    D, P, (ua, ub, v, m) = load(path); n = len(ua); T = scrambled(str(D["task"]))
    R = {}
    for tol in (.008, .015, .022, .03, .04, .05):
        for r in find(ua, ub, v, tol, .35, .15):
            ok = abs((r[1][:, None] == r[2][None]).sum()/(len(r[3])*n)-1) < .08 and len(r[3]) < n*.4 and np.bincount(r[1]).min() > .6*n/(r[1].max()+1)
            if ok: R.setdefault(r[0], r)                                          # a rule must add up, whatever the task
    R = list(R.values())
    if R: k0 = np.bincount([r[1].max() for r in R]).argmax(); R = [r for r in R if r[1].max() == k0]
    if len(R) < 3: print(path, "too few consistent rules"); return
    A, ia = pool([r[1] for r in R]); B, ib = pool([r[2] for r in R]); k = R[0][1].max()+1
    print(f"\n=== {path}: {len(R)} consistent neurons; {len(A)} distinct sorts of the first input, {len(B)} of the second; bin sizes {[np.bincount(x).tolist() for x in A[:2]]}")
    rules = merge(R); tie = solve(rules, n); i, j = np.indices((n, n)); print(f"  {len(rules)} clean rules: exactly right {((tie.sum(2) == 1) & tie[i, j, T]).mean():.4f}, answer always among the survivors {tie[i, j, T].mean():.4f}, survivors on average {tie.sum(2).mean():.1f}; rules hold on {np.round([np.mean(M == np.isin(T, S)) for M, S, _ in rules], 3).tolist()}")  # CHECK
    # Link the bins: a rule says "first's bin == second's bin", which ties the names used by one A-sort to one B-sort.
    link = {}
    for t, (_, a, b, S) in enumerate(R):
        x, y = A[ia[t]], B[ib[t]]; C = np.zeros((k, k), int)
        for s in range(k): C[np.bincount(x[a == s], minlength=k).argmax(), np.bincount(y[b == s], minlength=k).argmax()] += 1
        link.setdefault((ia[t], ib[t]), []).append((C.argmax(1), S))
    print("  which (first sort, second sort) pairs have a rule:", sorted(link))
    names = {("B", max(range(len(B)), key=lambda q: sum(l[1] == q for l in link))): np.arange(k)}; grew = True
    while grew:                                                                    # spread one naming through all linked sorts
        grew = False
        for (p, q), L in link.items():
            f = L[0][0]
            if ("B", q) in names and ("A", p) not in names: names["A", p] = names["B", q][f]; grew = True
            if ("A", p) in names and ("B", q) not in names: g = np.empty(k, int); g[f] = names["A", p]; names["B", q] = g; grew = True
    Q = [q for q in range(len(B)) if ("B", q) in names]; W = [p for p in range(len(A)) if ("A", p) in names]
    print(f"  linked {len(W)} and {len(Q)} of {k} sorts")
    if min(len(Q), len(W)) < k-1: print(f"  naming incomplete: {len(W)} and {len(Q)} of {k} sorts linked"); return
    code = np.array([names["B", q][B[q]] for q in Q]).T; back = np.array([names["A", p][A[p]] for p in W]).T     # b -> word, a -> inverse word
    def fill(X):
        # With k-1 of k objects placed, the last place is forced.
        return X if X.shape[1] == k else np.c_[X, [next(iter(set(range(k))-set(x))) if len(set(x)) == k-1 else -1 for x in X]]
    def choose(X, ids):
        """The k-1 or k sorts whose words are most often valid, distinct shuffles. Ties go to more sorts."""
        best = max(((np.mean([len(set(x)) == k and -1 not in x for x in fill(X[:, list(c)])]) + len(set(map(tuple, fill(X[:, list(c)]))))/n, len(c), c) for r in (k-1, k) for c in combinations(range(X.shape[1]), r)))
        return fill(X[:, list(best[2])]), [ids[t] for t in best[2]]
    code, Q = choose(code, Q); back, W = choose(back, W); nw = len(W)
    perm = lambda X: np.mean([len(set(x)) == k for x in X]); print(f"  code words that are shuffles of {k} objects: {perm(code):.3f} / {perm(back):.3f}; distinct {len(set(map(tuple, code)))} / {len(set(map(tuple, back)))}")
    # Answers use output positions; learn how those line up with the shared names from the rule answer-sets.
    V = np.zeros((k, k))
    for (p, q), L in link.items():
        for _, S in (L if p in W and q in Q else []): V[W.index(p)] += np.bincount(code[S, Q.index(q)], minlength=k)
    out = V.argmax(1)
    if nw == k-1: out[-1] = next(iter(set(range(k))-set(out[:-1])), 0)
    print(f"  trusted sorts: {len(W)} first, {len(Q)} second; output names", out.tolist(), "clear by", (np.sort(V, 1)[:, -1]/np.maximum(V.sum(1), 1)).round(2).tolist())
    word = {tuple(x): s for s, x in enumerate(code)}; res = np.full((n, n), -1)
    for a in range(n):
        at = {back[a, r]: out[r] for r in range(k)}                               # middle name -> output name
        for b in range(n): res[a, b] = word.get(tuple(at.get(x, -1) for x in code[b]), -1)
    print(f"  PROGRAM (code words, no network): right on {(res == T).sum()} of {n*n}")                      # CHECK
    json.dump(dict(first=back.tolist(), second=code.tolist(), out=out.tolist(), table=T.tolist(), neurons=len(R)), open(path.replace(".npz", ".json"), "w"))
if __name__ == "__main__":
    for f in sys.argv[1:]: run(f)
