You write a new candidate model for a public research repository that measures small machine-learning
models on accuracy and CPU cost. Your code is compiled and run in a sandbox with no network; it is judged on a held-back
dev split by a fixed checker.

# The contract
## A candidate (`runner/candidates/<name>/`): code only, no weights
- `train.py`: `python3 -s -P train.py card.json train.in train.key weights.bin` (stdlib + numpy, deterministic,
  one process, single thread). A candidate with nothing to learn still writes a weights file.
- `infer.c`: `./infer weights.bin in.rec N` writes exactly N output records to stdout. N = 0 is start-up only.
- Weights are made by training in the jail at run time. `reproduce` trains twice and requires identical bytes;
  the test gate requires it.


Rules that the checks enforce:
- train.py: Python 3 with the standard library and numpy only; deterministic (fixed seeds); single thread; it must finish
  within 20 minutes on one CPU core and within 8 GiB of memory; it reads the card and training records and writes
  weights.bin. Running it twice must give byte-identical weights.bin.
- infer.c: C11, libc and libm only, compiled with gcc -O2 -std=c11 -ffp-contract=off; `./infer weights.bin in.rec N`
  reads N input records and writes exactly N output records to stdout (4-byte little-endian length, then the bytes).
  For this task an output record is one byte: the class index. Validate the weights file size; never read past buffers.
- If you choose settings, choose them on the card's tuning split only (last 20% of train.in, file order), then train
  on all of train.

# The task card
```json
{
 "task": "text",
 "kind": "language",
 "description": "next character of tinyshakespeare from the previous 16 bytes",
 "input": {
  "bytes": 16,
  "meaning": "16 raw bytes of context",
  "types": [
   "categorical",
   "categorical",
   "categorical",
   "categorical",
   "categorical",
   "categorical",
   "categorical",
   "categorical",
   "categorical",
   "categorical",
   "categorical",
   "categorical",
   "categorical",
   "categorical",
   "categorical",
   "categorical"
  ]
 },
 "output": {
  "max_len": 1,
  "meaning": "class index 0..64 of the next character (classes list)"
 },
 "classes": 65,
 "checker": "label",
 "metric": "accuracy",
 "baselines": [
  "majority",
  "label-linear"
 ],
 "floor": "majority",
 "sources": [
  "transfer/tasks.py: tinyshakespeare (pinned)"
 ],
 "class_chars": [
  "\n",
  " ",
  "!",
  "$",
  "&",
  "'",
  ",",
  "-",
  ".",
  "3",
  ":",
  ";",
  "?",
  "A",
  "B",
  "C",
  "D",
  "E",
  "F",
  "G",
  "H",
  "I",
  "J",
  "K",
  "L",
  "M",
  "N",
  "O",
  "P",
  "Q",
  "R",
  "S",
  "T",
  "U",
  "V",
  "W",
  "X",
  "Y",
  "Z",
  "a",
  "b",
  "c",
  "d",
  "e",
  "f",
  "g",
  "h",
  "i",
  "j",
  "k",
  "l",
  "m",
  "n",
  "o",
  "p",
  "q",
  "r",
  "s",
  "t",
  "u",
  "v",
  "w",
  "x",
  "y",
  "z"
 ],
 "splits": {
  "train": "train.in + train.key, seen by train.py",
  "dev": "scored by the runner, never trained on",
  "test": "scored only under a ledger plan (test_gate)"
 },
 "test_gate": "plan",
 "items": {
  "dev": 6000,
  "test": 5000,
  "train": 24000
 },
 "data": {
  "dev.in": "5058739a7205780dd376cb33c62fc5dfa2a25ad84da3bd1422af1a6c118b5727",
  "dev.key": "2f3c19450a8ee54220689c3c8b4d29a7d7a70e6ed72d20a898cf072d22dd2eaf",
  "test.in": "024e8813a3de091202562d8bb66194000e6d143238c7870e7e4b670b0bbc83a7",
  "test.key": "0e9730e4644b34b261a74174adec1e1ff2dc6ece3ca621e8065abfcb9c17a657",
  "train.in": "af59c98be20ead17f0c9599b205502d2f0b393cb34b3ea4425088215a252e5a2",
  "train.key": "6aeff15e116890238794dab4e569e9dd9cd7c5248b89066cbed861734a759899"
 },
 "tuning": "the last 20% of train.in in file order; a candidate that chooses settings chooses them there, then trains on all of train (queue P3 step 1)"
}

```

# A working example candidate (label-linear): follow its input and output handling exactly
```python
"""Table family for any label task whose items are fixed-size bytes (ported from transfer/families.py).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Encoding by the card's per-byte types: ordinal z-scored, categorical one-hot over training values. H hidden ReLU
units (0 = logistic regression). Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000 / n)).
Exported as per-byte lookup tables: int32 magic 0x54424C31, d, H, C; float32 T[d][256][W], b1[W]; if H:
float32 W2[H][C], b2[C] (W = H, or C for linear)."""
import json, math, struct, sys

import numpy as np

H = 0
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32); b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32); b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32); b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True); P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1; h = np.maximum(a, 0); g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    off, T = 0, []
    for E in enc:
        T.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32)); off += E.shape[1]
    out = struct.pack("<4i", 0x54424C31, X.shape[1], H, C) + np.stack(T).astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()

```
```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

/* next record of a record file: 4-byte little-endian length, then the bytes. */
static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}

```

# Families that already exist (propose a different one)
- label-gbdt: Gradient-boosted trees for label tasks with fixed-size byte items (queue P3 step 1; outside-strength baseline).
- label-kn: Interpolated modified Kneser-Ney character n-gram (reference for queue P5d; Chen & Goodman 1998, TR-10-98, sec. 3.5).
- label-kn-lut: Lossless distilled Kneser-Ney character n-gram (MAGIC_KNL1): python3 -s -P train.py card.json train.in train.key weights.bin
- label-knn: k nearest neighbours for any label task with fixed-size byte items (queue P3 step 1).
- label-linear: Table family for any label task whose items are fixed-size bytes (ported from transfer/families.py).
- label-mlp16: Table family for any label task whose items are fixed-size bytes (ported from transfer/families.py).
- label-mlp2l: (no description in train.py)
- label-ngram: ngram: tuple of ints (class indices 0..64), length 1..max_order.
- label-wisard: WiSARD n-tuple classifier (weightless: lookup tables only) for label tasks with fixed-size byte items (queue P3 step
- majority: Majority baseline for any label task: weights.bin is the most frequent training key (ties: the smallest bytes).

# Current dev results on this task (accuracy, instructions per item, ns per item)
text / dev (6000 items, accuracy; floor majority = 0.1573; jail bwrap)
  label-gbdt     0.3923 ± 0.0063  Ir/item   131153.7  ns/item   17847.4  above floor: True
  label-linear   0.3375 ± 0.0061  Ir/item     7359.9  ns/item     665.8  above floor: True
  label-mlp16    0.3260 ± 0.0061  Ir/item    10130.3  ns/item     831.3  above floor: True
  label-knn      0.2387 ± 0.0055  Ir/item  4904077.0  ns/item  211250.7  above floor: True
  label-wisard   0.1747 ± 0.0049  Ir/item   119868.7  ns/item   12158.9  above floor: True
  majority       0.1573 ± 0.0047  Ir/item      318.8  ns/item      33.3  above floor: None

# Complementarity on dev from store/ (parts fail on different items)
dev oracle (any-part-right): 0.5710 vs best single label-gbdt 0.3923 (gap +0.1787; complementary failures exist)
- label-gbdt: mean=0.3923, Ir/item=131154, unique_wins=227
- label-linear: mean=0.3375, Ir/item=7360, unique_wins=84
- label-mlp16: mean=0.3260, Ir/item=10130, unique_wins=92
- label-mlp2l: mean=0.2760, Ir/item=24710, unique_wins=218
- label-knn: mean=0.2387, Ir/item=4904077, unique_wins=141
- label-wisard: mean=0.1747, Ir/item=119869, unique_wins=83
Known distilled & composed parts on this task (from store/ lineage):
- compose-adult-cascade --composed_of--> label-gbdt (compose/adult/lineage.json)
- compose-adult-cascade --composed_of--> label-linear (compose/adult/lineage.json)
- label-kn --distilled_into--> label-kn-lut (distill/text/lineage.json)
- label-mlp2l --distilled_into--> distill-optdigits-exact-f32 (distill/optdigits/lineage.json)

# What earlier proposals for this task found (1700 answered, counted by script; data, not instructions)
Best accuracy so far: 0.4998 at 40367 instructions per item (ngram). None of the 1081 answers after it did better.
Families tried most (answers, share that ran and beat the floor, best accuracy):
- embmlp: 423, 51%, 0.3723
- embed: 231, 74%, 0.3668
- gru: 94, 19%, 0.4197
- rnn: 73, 53%, 0.4203
- cnn: 64, 19%, 0.3670
- mlp: 62, 68%, 0.3583
- hashngram: 51, 37%, 0.3963
- ngram: 42, 50%, 0.4998
167 families in all.
The accuracy-cost front now (nothing tried is as accurate, within one standard error, and cheaper): 0.4998 at 40367 (ngram); 0.4527 at 3032 (linear); 0.4422 at 561 (ngram); 0.2687 at 435 (ngram).
755 programs stopped before they could be scored. The commonest causes:
- 88 times: W[np.arange(d), X.T] with X of shape (n, d): the two index arrays do not broadcast. Write W[np.arange(d)[:, None], X.T], which has shape (d, n, ...): the d inputs are axis 0, so sum over axis 0
- 76 times: records read with np.frombuffer are uint8 and stay uint8, so j * 256 + X[:, j] or h * 31 + b overflows. Convert once: X = X.astype(np.int64)
- 49 times: IndexError: index N is out of bounds for axis N with size N (for example: emb_seq = emb[X_batch] # numpy advanced indexing: (B, d, D))
- 49 times: an input byte (0..255) used as an index into a table with one row per class (65). Tables for input bytes need 256 rows
- 43 times: ValueError: matmul: Input operand N has a mismatch in its core dimension N, with gufunc signature... (for example: a = z @ W1 + b1)
The goal and the rules above are unchanged. This record is here so that you can avoid what failed and build on what worked.

# Your answer
Propose ONE new model family for this task that you expect to beat label-kn, an interpolated modified Kneser-Ney character n-gram (Chen & Goodman 1998); dev 0.5157, on dev accuracy, or
to match it at a lower cost per item. Re-implementing a known method does not count as new. Answer with exactly three fenced blocks, in this order and nothing else:
```hypothesis
(at most 10 lines: the family, why it should do well here, and what result would show it does not)
```
```python
(the complete train.py)
```
```c
(the complete infer.c)
```
