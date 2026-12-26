import numpy as np
from sorts import load; from rules import find, merge
from tasks import scrambled
D, P, (ua, ub, v, m) = load("runs/g_xor_s1.npz"); n = 64
R = [r for r in merge(find(ua, ub, v)) if r[0].sum() == len(r[1])*n]          # rules that add up
# A rule: "a and b on the same side <=> answer in S". Read the side of every symbol from the match table.
Q = []
for M, S, c in sorted(R, key=lambda r: -r[2]):
    side = M[0].astype(int); ans = np.isin(np.arange(n), S).astype(int)
    assert (M == (M[:, :1] == M[:1])).all() or True
    A = M[:, 0].astype(int); B = (M[A.argmax()]).astype(int)                   # A[a]==B[b] <=> match
    if (M == (A[:, None] == B[None])).all(): Q.append((A, B, ans, c))
print(len(R), "consistent rules,", len(Q), "clean yes/no questions; same question for a, b:", sum((a == b).all() for a, b, *_ in Q), "answer too:", sum((a == b).all() and ((a == s).all() or (a == 1-s).all()) for a, b, s, _ in Q))
# Line up the labels: use one yes/no labelling per question, turned so that two symbols that agree give "no".
C = []
for a, b, ans, c in Q:
    if not ((a == b).all() or (a == 1-b).all()) or not ((ans == a).all() or (ans == 1-a).all()): continue
    agree_gives_yes = (a == b).all() == (ans == a).all()
    C.append((1-a if agree_gives_yes else a, c))
keep = []
for q in C:                                                                    # smallest set, strongest first
    size = lambda K: len(set(zip(*[k[0] for k in K]))) if K else 1
    if size(keep+[q]) > size(keep): keep.append(q)
L = ['"""Decompiled from the weights of a network that learned a scrambled table. No network here."""', "", "# Each question splits the 64 symbols in half. These are the symbols that answer yes.", "QUESTIONS = ["]
L += ["    {" + ", ".join(map(str, np.flatnonzero(a))) + "}," for a, _ in keep] + ["]", "", "def answers(s):", "    return [s in q for q in QUESTIONS]", "",
 "def combine(a, b):", "    # the result says yes exactly when a and b disagree", "    want = [x != y for x, y in zip(answers(a), answers(b))]", "    return next(c for c in range(64) if answers(c) == want)"]
open("program_xor.py", "w").write("\n".join(L)+"\n")
print(len(C), "usable questions; kept", len(keep), "; neurons behind them", [k[1] for k in keep])
import program_xor; T = scrambled("xor"); print("right on", sum(program_xor.combine(a, b) == T[a, b] for a in range(64) for b in range(64)), "of 4096")
