```hypothesis
Family: label-gam — a binned generalized additive model for fixed-size byte items: one learned table per byte column
(main effects over the card's 255 quantile bins / category codes), plus a small set of pairwise interaction tables
(byte-pair 256x256 tables), trained by cyclic Newton updates on per-cell gradient/Hessian sums (bincount), with L2.
Why here: Adult's signal is largely additive in binned columns (like label-linear, ~0.852 at ~60 ns/item) but key
columns interact (e.g. ordinal x categorical cells); a few selected interaction tables should recover most of the
gap to gbdt/mlp16 while inference stays at ~35 table lookups + adds per item (few hundred Ir/item, like label-linear).
Settings (lambda, pair set) are chosen on the card's tuning split only; training is deterministic bincount arithmetic
(no RNG, no BLAS), so reproduce passes trivially.
Result that would show it does not: dev accuracy at or below label-linear (~0.852), or accuracy gains only with cost
near mlp16/gbdt levels — i.e. interactions add nothing cheap.
```

```python
"""label-gam: binned additive model + selected pairwise interactions for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, no BLAS)
Model: score = sum_j T[j][x_j] + sum_(a,b) in P M[(a,b)][x_a*256+x_b]; logistic loss, cyclic Newton updates
with per-cell Hessian sums + L2. Hyperparameters (lambda) and the interaction pair set are chosen on the card's
tuning split (last 20% of train.in in file order), then the final model is trained on all of train.
Weights: int32 magic 0x314D4147 ('GAM1'), d, P, 0; float32 T[d][256]; then per pair int32 a,b and float32 M[65536]."""
import json, struct, sys

import numpy as np

MAGIC = 0x314D4147  # "GAM1"
ETA = 0.5           # Newton shrinkage
R_M = 30            # rounds over main-effect tables
R_P = 12            # rounds over interaction tables
R_SEL = 3           # rounds used when scoring a candidate pair on the tuning split
MAX_P = 24          # max interaction tables kept
LAMBDAS = (2.0, 8.0, 32.0)


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(f):
    return 1.0 / (1.0 + np.exp(-np.clip(f, -30.0, 30.0)))


def gh(F, y):
    p = sigmoid(F)
    return p - y, p * (1.0 - p)


def forward(X, T, PT):
    F = np.zeros(X.shape[0])
    for j in range(X.shape[1]):
        F += T[j][X[:, j]]
    for (a, b), M in PT.items():
        F += M[X[:, a] * 256 + X[:, b]]
    return F


def logloss(F, y):
    p = sigmoid(F)
    return -np.mean(y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12))


def fit(X, y, mains, pairs, lam, rm, rp, F=None, T=None, PT=None):
    n, d = X.shape
    if F is None:
        F = np.zeros(n)
    if T is None:
        T = np.zeros((d, 256))
    if PT is None:
        PT = {}
    g, h = gh(F, y)
    for _ in range(rm):
        for j in mains:
            gs = np.bincount(X[:, j], weights=g, minlength=256)
            hs = np.bincount(X[:, j], weights=h, minlength=256)
            upd = ETA * gs / (hs + lam)
            T[j] -= upd
            F -= upd[X[:, j]]
            g, h = gh(F, y)
    for _ in range(rp):
        for (a, b) in pairs:
            idx = X[:, a] * 256 + X[:, b]
            gs = np.bincount(idx, weights=g, minlength=65536)
            hs = np.bincount(idx, weights=h, minlength=65536)
            upd = ETA * gs / (hs + lam)
            M = PT.get((a, b))
            if M is None:
                M = PT[(a, b)] = np.zeros(65536)
            M -= upd
            F -= upd[idx]
            g, h = gh(F, y)
    return F, T, PT


def fit_one_pair(F0, X, y, a, b, lam, rounds):
    F = F0.copy()
    M = np.zeros(65536)
    g, h = gh(F, y)
    for _ in range(rounds):
        idx = X[:, a] * 256 + X[:, b]
        gs = np.bincount(idx, weights=g, minlength=65536)
        hs = np.bincount(idx, weights=h, minlength=65536)
        upd = ETA * gs / (hs + lam)
        M -= upd
        F -= upd[idx]
        g, h = gh(F, y)
    return M


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).astype(np.int64).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    n80 = n - n // 5  # tuning split = last 20% in file order
    Xtr, ytr, Xt, yt = X[:n80], y[:n80], X[n80:], y[n80:]
    mains = list(range(d))

    # 1) choose lambda on the tuning split (mains only)
    best_lam, best_acc = None, -1.0
    for lam in LAMBDAS:
        _, T, _ = fit(Xtr, ytr, mains, [], lam, R_M, 0)
        acc = float(np.mean((forward(Xt, T, {}) > 0.0) == (yt > 0.5)))
        if acc > best_acc + 1e-12:
            best_lam, best_acc = lam, acc

    # 2) choose interaction pairs on the tuning split
    _, T, _ = fit(Xtr, ytr, mains, [], best_lam, R_M, 0)
    F0 = forward(Xtr, T, {})
    base = logloss(forward(Xt, T, {}), yt)
    gains = []
    for a in range(d):
        for b in range(a + 1, d):
            M = fit_one_pair(F0, Xtr, ytr, a, b, best_lam, R_SEL)
            gain = base - logloss(forward(Xt, T, {(a, b): M}), yt)
            if gain > 1e-4:
                gains.append((gain, a, b))
    gains.sort(key=lambda t: (-t[0], t[1], t[2]))
    pairs = [(a, b) for _, a, b in gains[:MAX_P]]

    # 3) final model on all of train with the chosen settings
    F, T, PT = fit(X, y, mains, pairs, best_lam, R_M, R_P)

    out = struct.pack("<4i", MAGIC, d, len(pairs), 0)
    out += T.astype("<f4").tobytes()
    for (a, b) in pairs:
        out += struct.pack("<2i", a, b) + PT[(a, b)].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-gam inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x314D4147, d, P, 0; float32 T[d][256]; then per pair int32 a,b + float32 M[65536].
 * Score = sum_j T[j][x_j] + sum_p M_p[x_a*256+x_b]; output byte = score > 0 ? 1 : 0. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x314D4147) { fprintf(stderr, "bad weights\n"); return 3; }
    long d = hd[1], P = hd[2];
    if (d < 1 || d > 256 || P < 0 || P > 512) { fprintf(stderr, "bad weights header\n"); return 3; }
    double expect = 16.0 + 4.0 * ((double)d * 256 + 2.0 * P + 65536.0 * P);
    if ((double)nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4);
    const int32_t *pj = (const int32_t *)(T + d * 256);
    const float *PT = (const float *)(pj + 2 * P);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != d) { fprintf(stderr, "item %ld is %u bytes, not %ld\n", i, k, d); return 3; }
        double s = 0.0;
        for (long j = 0; j < d; j++) s += T[j * 256 + xi[j]];
        for (long p = 0; p < P; p++) {
            long a = pj[2 * p], b = pj[2 * p + 1];
            s += PT[p * 65536 + (long)xi[a] * 256 + xi[b]];
        }
        unsigned char o = s > 0.0 ? 1 : 0;
        put_rec(stdout, &o, 1);
    }
    return 0;
}
```