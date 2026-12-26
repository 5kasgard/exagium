```hypothesis
Family: label-pairtab — multinomial logistic regression over per-byte value tables (64 self terms)
plus all 2080 pairwise pixel-count product terms x_j*x_k (j<=k), each with its own 257-entry table.
Why: on 8x8 digits, digit identity depends strongly on joint ink at pixel pairs (strokes, holes);
pairwise features recover most of what RBF/poly kernels got (poly 0.9895, krr 0.9916) but export
as flat lookup tables, so inference is pure adds. A kernel/KRR could not run in infer.c cheaply;
tables can (~18k Ir/item, under gbdt's 41.7k) while keeping near-kernel accuracy.
Training: Adam on the table parameters (scatter via bincount), L2 chosen on the tuning split
(last 20% of train.in), then retrained on all of train; export keeps the 64 self tables plus the
1024 strongest cross tables (ranked by max |weight| on train) for a fixed, cheap inference cost.
Falsified if: dev accuracy stays below label-gbdt's 0.9791, or cost per item exceeds it.
```

```python
"""label-pairtab: logistic regression over per-byte tables (64 self) + pairwise product tables (x_j*x_k).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
L2 is chosen on the tuning split (last 20% of train.in, file order), then the model is retrained on all of train.
Weights: int32 magic 0x50325631, d, C, F; then F pairs of int32 (j,k) (j==k means the self term, value = x_j);
then float32 tables T[F][257][C] (row index = value, self: x_j, cross: min(x_j*x_k,256)); then float32 bias[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, struct, sys

import numpy as np

PAIR_KEEP = 1024          # cross tables kept at export (self tables always kept)
SEED, LR, BATCH = 1, 3e-3, 256
LAMS = [1e-4, 3e-4, 1e-3]  # tuning-split choice
EPOCHS_SEL, EPOCHS_FULL = 100, 140
ROWS = 257                 # values 0..256


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax(S):
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    return P


def fit(V, y, C, lam, epochs, seed):
    n, F = V.shape
    R = ROWS
    rng = np.random.default_rng(seed)
    P = np.zeros((F * R, C), np.float32)
    b = np.zeros(C, np.float32)
    m, v = np.zeros_like(P), np.zeros_like(P)
    mb, vb = np.zeros(C, np.float32), np.zeros(C, np.float32)
    fr = np.arange(F)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Vb = V[idx]
            it = fr[None, :] * R + Vb              # (B,F) flat row index per feature
            S = P[it].sum(axis=1) + b              # (B,C)
            g = softmax(S)
            g[np.arange(len(idx)), y[idx]] -= 1.0
            g = (g / len(idx)).astype(np.float32)
            flat = it.ravel()
            dP = np.empty((F * R, C), np.float32)
            for c in range(C):
                w = np.broadcast_to(g[:, None, c], Vb.shape).ravel()
                dP[:, c] = np.bincount(flat, weights=w, minlength=F * R)
            dP += lam * P
            gb = g.sum(axis=0)
            t += 1
            m *= 0.9; m += 0.1 * dP; v *= 0.999; v += 0.001 * dP * dP
            P -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return P, b


def predict(V, P, b, C):
    n, F = V.shape
    fr = np.arange(F)
    out = np.empty(n, np.int64)
    for s in range(0, n, 512):
        Vb = V[s:s + 512]
        S = P[fr[None, :] * ROWS + Vb].sum(axis=1) + b
        out[s:s + 512] = S.argmax(axis=1)
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    ju, ku = np.triu_indices(d, 0)                      # j <= k, includes self pairs
    XI = X.astype(np.int32)
    Cross = (XI[:, :, None] * XI[:, None, :])[:, ju, ku]  # (n, d(d+1)/2), values 0..256
    Cross = np.minimum(Cross, 256)
    V = np.concatenate([X.astype(np.int32), Cross], axis=1)  # (n, 64 + 2080)
    F0 = V.shape[1]

    ntr = n - n // 5                                    # tuning = last 20%, file order
    best_lam, best_acc = LAMS[0], -1.0
    for lam in LAMS:
        P, b = fit(V[:ntr], y[:ntr], C, lam, EPOCHS_SEL, SEED)
        acc = float((predict(V[ntr:], P, b, C) == y[ntr:]).mean())
        if acc > best_acc:
            best_lam, best_acc = lam, acc

    P, b = fit(V, y, C, best_lam, EPOCHS_FULL, SEED)

    # keep all self tables + the PAIR_KEEP strongest cross tables (ranked on train weights)
    cross_scores = np.abs(P[64 * ROWS:].reshape(F0 - 64, ROWS, C)).max(axis=(1, 2))
    keep = np.sort(np.argsort(-cross_scores, kind="stable")[:PAIR_KEEP])
    pairs = [(j, j) for j in range(d)] + [(int(ju[64 + p]), int(ku[64 + p])) for p in keep]
    F = len(pairs)
    T = np.empty((F, ROWS, C), np.float32)
    T[:d] = P[:64 * ROWS].reshape(d, ROWS, C)
    for i, p in enumerate(keep):
        T[d + i] = P[(64 + p) * ROWS:(65 + p) * ROWS]

    out = struct.pack("<4i", 0x50325631, d, C, F)
    out += np.array(pairs, dtype="<i4").tobytes()
    out += T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-pairtab inference: ./infer weights.bin in.rec N
 * Each record is d bytes of pixel counts. Score = bias + sum_f T[f][value_f], where value_f is
 * x_j for a self pair (j==j) and min(x_j*x_k,256) for a cross pair. Output: one byte, argmax class
 * (first max wins). Format: see train.py (magic 0x50325631, d, C, F, F int32 pairs, T[F][257][C] f32, bias f32). */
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

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x50325631) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = hd[1], C = hd[2], F = hd[3];
    if (d < 1 || d > 65536 || C < 1 || C > 256 || F < d || F > 1000000 ||
        nw != 16 + 8L * F + 4L * F * 257 * C + 4L * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const int32_t *pr = hd + 4;
    const float *T = (const float *)(pr + 2L * F), *bias = T + (long)F * 257 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float acc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = bias[c];
        for (int f = 0; f < F; f++) {
            int j = pr[2 * f], kk = pr[2 * f + 1];
            int v = (j == kk) ? xi[j] : xi[j] * xi[kk];
            if (v > 256) v = 256;
            const float *row = T + ((long)f * 257 + v) * C;
            for (int c = 0; c < C; c++) acc[c] += row[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    return 0;
}
```