"""Decompiled from the weights of a network that learned a scrambled table. No network here."""

# Each question splits the 64 symbols in half. These are the symbols that answer yes.
QUESTIONS = [
    {0, 1, 2, 4, 5, 6, 7, 12, 13, 15, 17, 19, 22, 23, 25, 26, 28, 29, 32, 33, 36, 37, 41, 44, 46, 47, 52, 53, 55, 56, 58, 62},
    {1, 2, 3, 6, 7, 10, 11, 16, 17, 19, 20, 21, 23, 24, 25, 27, 28, 29, 30, 32, 35, 36, 38, 42, 44, 45, 48, 52, 55, 59, 61, 62},
    {1, 7, 9, 10, 13, 17, 19, 20, 23, 26, 27, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 40, 45, 47, 49, 50, 53, 54, 56, 58, 59, 63},
    {2, 5, 7, 8, 9, 10, 12, 13, 16, 18, 21, 22, 23, 24, 29, 30, 31, 35, 36, 37, 38, 39, 42, 44, 46, 47, 49, 51, 52, 53, 62, 63},
    {1, 2, 4, 6, 8, 10, 11, 12, 14, 16, 19, 23, 27, 30, 36, 37, 39, 41, 42, 43, 46, 49, 50, 53, 54, 55, 56, 58, 59, 61, 62, 63},
    {0, 5, 9, 10, 11, 14, 17, 19, 23, 24, 25, 26, 27, 29, 38, 39, 40, 41, 42, 45, 46, 47, 48, 49, 50, 51, 52, 53, 55, 58, 60, 62},
]

def answers(s):
    return [s in q for q in QUESTIONS]

def combine(a, b):
    # the result says yes exactly when a and b disagree
    want = [x != y for x, y in zip(answers(a), answers(b))]
    return next(c for c in range(64) if answers(c) == want)
