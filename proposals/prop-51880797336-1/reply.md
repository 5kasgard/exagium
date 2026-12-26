```hypothesis
Family: label-rffridge — ridge regression on Random Fourier Features (Rahimi & Recht 2007) approximating an RBF kernel.
Why: optdigits classes are smooth manifolds in pixel space; an RBF kernel machine is near state-of-the-art here (~0.99),
and RFF makes the model exactly exportable as per-byte lookup tables (cos(z_j*w_jr + b_r) sums over bytes), so inference
is the same cheap table-add + linear readout as label-linear (~5k Ir/item) while accuracy should approach/beat
label-gbdt (0.9791) at a fraction of its 41743 Ir/item. Hyperparameters (kernel bandwidth, ridge lambda) are chosen on
the card's tuning split (last 20% of train.in), then refit on all of train; seed fixed, closed-form solve is deterministic.
Falsified if: dev accuracy < 0.9791, or accuracy beats label-gbdt only when R is raised so that Ir/item exceeds ~42k.
```

```python
"""label-rffridge: ridge regression on Random Fourier Features for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features: phi(x)_r = cos(gamma * sum_j z_j(x) * w_jr + b_r), w ~ N(0,1), z = per-byte z-score of the fitting subset;
gamma, lambda chosen on the tuning split (last 20% of train.in, file order), then refit on all of train with seed 1.
Weights format: int32 magic 0x31464652 ("RFF1"), d, R, C; float32 T[d][256][R] (per-byte cos tables),
float32 W2[R][C], float32 b2[C] (bias fitted as an extra ones column)."""
import json, math, struct, sys

import numpy as np

R, SEED = 300, 1
GAMMAS, LAMS = [1.0 / 8.0, 1.0 / 11.3137085, 1.0 / 16.0], [0.03, 0.3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_tables(Xfit, gamma, rng):
    d = Xfit.shape[1]
    mu = Xfit.mean(axis=0)
    sd = Xfit.std(axis=0)
    sd[sd == 0] = 1.0
    W = rng.normal(0.0, 1.0, (d, R)) * math.sqrt(gamma)
    b = rng.uniform(0.0, 2.0 * math.pi, R)
    v = np.arange(256, dtype=np.float64)
    T = np.empty((d, 256, R), dtype=np.float32)
    for j in range(d):
        z = (v - mu[j]) / sd[j]
        T[j] = np.cos(z[:, None] * W[j][None, :] + b[None, :]).astype(np.float32)
    return T


def phi(T, X):
    n, d = X.shape
    P = np.zeros((n, R), dtype=np.float64)
    for j in range(d):
        P += T[j][X[:, j]]
    return P


def fit_predict(Ptr, ytr, lam, Pte=None):
    n = Ptr.shape[0]
    Y = np.zeros((n, 10), dtype=np.float64)
    Y[np.arange(n), ytr] = 1.0
    A = np.hstack([Ptr, np.ones((n, 1))])
    G = A.T @ A + lam * np.eye(A.shape[1])
    G[-1, -1] -= lam  # don't penalize bias
    coef = np.linalg.solve(G, A.T @ Y)
    if Pte is None:
        return None, coef
    return np.hstack([Pte, np.ones((Pte.shape[0], 1))]) @ coef, coef


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    m = n - n // 5  # tuning split: last 20% in file order
    best = (-1.0, None)
    for g in GAMMAS:
        for lam in LAMS:
            rng = np.random.default_rng(SEED)
            T = make_tables(X[:m], g, rng)
            Ptr = phi(T, X[:m])
            Pva = phi(T, X[m:])
            S, _ = fit_predict(Ptr, y[:m], lam, Pva)
            acc = float((S.argmax(axis=1) == y[m:]).mean())
            if acc > best[0]:
                best = (acc, (g, lam))
    gamma, lam = best[1]
    rng = np.random.default_rng(SEED)
    T = make_tables(X, gamma, rng)
    P = phi(T, X)
    _, coef = fit_predict(P, y, lam)
    W2 = coef[:-1].astype(np.float32)
    b2 = np.array([coef[-1]], dtype=np.float32) if coef.ndim == 1 else coef[-1:].astype(np.float32)
    out = (struct.pack("<4i", 0x31464652, X.shape[1], R, card["classes"])
           + np.ascontiguousarray(T).astype("<f4").tobytes()
           + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rffridge inference: ./infer weights.bin in.rec N
 * Random Fourier Features: acc[r] = sum_j T[j][x_j][r]; score[c] = b2[c] + sum_r acc[r]*W2[r][c]; argmax (first wins).
 * Weights: int32 magic 0x31464652, d, R, C; float32 T[d][256][R]; float32 W2[R][C]; float32 b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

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
    if (nw < 16 || hd[0] != 0x31464652) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], R = hd[2], C = hd[3];
    if (d < 1 || R < 1 || C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * R + (long)R * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *W2 = T + (long)d * 256 * R, *b2 = W2 + (long)R * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * R), *s = malloc(sizeof(float) * C);
    if (!acc || !s) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int r = 0; r < R; r++) acc[r] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * R;
            for (int r = 0; r < R; r++) acc[r] += t[r];
        }
        for (int c = 0; c < C; c++) {
            float v = b2[c];
            for (int r = 0; r < R; r++) v += acc[r] * W2[(long)r * C + c];
            s[c] = v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```