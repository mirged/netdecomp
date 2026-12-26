# netdecomp

Train a tiny neural network on a puzzle, then turn its weights back into a program you can read.

Everything is NumPy, and it all ran on an Android phone.

## Run it

```
pip install numpy
python program_xor.py                                       # a recovered program; no network needed
python -c "from program_xor import *; print(combine(3, 8))"
python names.py runs/g_a5_s1.npz                            # weights in, program out
```

`index.html` is a page where two recovered programs run live. Open it in a browser.

## What came out

- **Addition mod 59.** The network adds with waves. The recovered loop of cosines gets all 3,481 sums right (`program_add.py`),
  though it explains only about 79% of the variation in the network's scores.
- **Multiplication mod 59.** It re-sorted the numbers so that multiplying became adding, as logarithms do. The recovered program
  (`program_mul.py`) misses 28 products. In every one the two numbers add up to 59.
- **XOR on 64 scrambled names.** Six yes/no questions about each symbol, compared one by one: 4,096 of 4,096 (`program_xor.py`).
- **60 scrambled symbols that were secretly the rotations of an icosahedron.** The decompiler worked out that each symbol shuffles
  five hidden objects. Its program gets all 3,600 combinations right on its best runs.

## How reliable is it?

For the 60-symbol puzzle, by network:

| Networks | Share of the table the program gets right |
|---|---|
| three the decompiler was tuned on | 100%, 100%, 57% |
| three new ones, with the decompiler frozen (`frozen.txt`) | 97%, no program, no program |
| one that only memorized | correctly refused |

Wrap-around addition on 60 scrambled names was only partly read, and the networks never fully learned three other puzzles.
The 60-symbol networks also use other methods that this decompiler cannot read yet.

That networks like these add with waves was already known from published research. No literature search was done for the rest.

## Files

| File | What it does |
|---|---|
| `train.py`, `train2.py`, `tasks.py` | train the networks, and define the puzzles |
| `decompile.py`, `neurons.py`, `emit.py` | look for waves and write them out as code |
| `shapes.py`, `sorts.py`, `rules.py`, `names.py` | the version that assumes nothing about waves |
| `extra.py`, `blindspot.py`, `why.py` | follow-up experiments |
| `emit_xor.py` | writes `program_xor.py` |
| `runs/` | the trained networks |

## License

[MIT](LICENSE)
