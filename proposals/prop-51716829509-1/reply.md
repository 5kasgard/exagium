```hypothesis
Family: label-nystrom — Nyström-approximated RBF kernel ridge regression.
Why: an exact RBF-kernel classifier is near state of the art on optdigits (~0.98), but the full
kernel is O(n^2). Nyström landmarks (k-means centers, seeded, deterministic) give a feature map
phi(x) = exp(-gamma ||x - c_i||^2) with m ~= 128-256 centers; ridge on top is solved in closed
form (deterministic, no SGD). Nonlinear boundaries should capture digit-shape curvature that
label-linear's single hyperplane misses, plausibly matching or beating label-gbdt (0.9791).
Cost: inference is 64*m table adds (precomputed per-byte squared-distance contributions),
m exps, and an m*C dot — with m=256 that is ~20-30k instructions/item, at or below gbdt's 41743.
Gamma, m, lambda are picked on the card's tuning split (last 20% of train.in), then refit on all
of train; training is closed-form + seeded k-means so two runs are byte-identical.
Falsifier: if tuning-split accuracy of the best (gamma, m, lambda) stays at or below
label-linear (0.9613), the kernel view adds nothing here and the family fails.
```

```python
"""Nyström kernel-ridge family for label tasks with fixed-size byte items (label-nystrom).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single process)
Pixels are z-scored per byte; k-means landmarks (k-means++ init, seeded) define RBF random
features phi(x)_i = exp(-gamma ||x - c_i||^2); ridge to one-hot targets is solved in closed form.
Hyperparameters (gamma, m, lambda) are chosen on the card's tuning split = last 20% of train.in
in file order, then the model is refit on all of train.
Weights format: int32 magic 0x4E595331, d, m, C; float32 gamma; float32 T[d][256][m] where
T[j][v][i] = (zscore_j(v) - c_i[j])^2; float32 W2[m][C]; float32 b2[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x4E595331
SEED = 1
GAMMAS = [0.01, 0.03, 0.1]
MS = [128, 256]
LAMS = [1e-3, 1e-2, 1e-1]
KM_ITERS = 12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dist2(X, Cc):
    return (X * X).sum(1)[:, None] - 2.0 * (X @ Cc.T) + (Cc * Cc).sum(1)[None, :]


def kmeans(X, m):
    rng = np.random.default_rng(SEED)
    n = X.shape[0]
    chosen = [int(rng.integers(n))]
    d2 = ((X - X[chosen[0]]) ** 2).sum(1)
    for _ in range(m - 1):
        tot = float(d2.sum())
        if tot <= 1e-12:
            chosen.append(int(rng.integers(n)))
        else:
            chosen.append(int(rng.choice(n, p=d2 / tot)))
        d2 = np.minimum(d2, ((X - X[chosen[-1]]) ** 2).sum(1))
    Cc = X[chosen].copy()
    for _ in range(KM_ITERS):
        lab = dist2(X, Cc).argmin(1)
        for c in range(m):
            msk = lab == c
            if msk.any():
                Cc[c] = X[msk].mean(0)
    return Cc


def fit(Xz, Y, Cc, gamma, lam):
    Phi = np.exp(-gamma * dist2(Xz, Cc))
    A = Phi.T @ Phi + lam * np.eye(Cc.shape[0])
    Wb = np.linalg.solve(A, Phi.T @ Y)
    b = Y.mean(0) - Phi.mean(0) @ Wb
    return Wb, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd == 0.0] = 1.0
    Z = (X - mu) / sd
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0

    # tuning split: last 20% of train.in in file order
    cut = n - n // 5
    Zf, Yf, Zt, yt = Z[:cut], Y[:cut], Z[cut:], y[cut:]

    best = None
    for m in MS:
        Cc = kmeans(Zf, m)
        for gamma in GAMMAS:
            for lam in LAMS:
                Wb, b = fit(Zf, Yf, Cc, gamma, lam)
                sc = np.exp(-gamma * dist2(Zt, Cc)) @ Wb + b
                acc = float((sc.argmax(1) == yt).mean())
                if best is None or acc > best[0]:
                    best = (acc, m, gamma, lam)
    _, m, gamma, lam = best

    Cc = kmeans(Z, m)
    Wb, b = fit(Z, Y, Cc, gamma, lam)

    a = ((np.arange(256) - mu) / sd)[:, None]        # (256, d) z-scored byte values
    diff = a[:, :, None] - np.ascontiguousarray(Cc.T)[:, None, :]  # (d, 256, m)
    T = (diff * diff).astype("<f4")
    out = (struct.pack("<4if", MAGIC, d, m, C, gamma)
           + T.tobytes()
           + Wb.astype("<f4").tobytes()
           + b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Nyström kernel-ridge family (label-nystrom): ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format: int32 magic 0x4E595331, d, m, C; float32 gamma; float32 T[d][256][m];
 * float32 W2[m][C]; float32 b2[C]. Score_c = b2[c] + sum_i exp(-gamma*acc_i) * W2[i][c],
 * where acc_i = sum_j T[j][x_j][i] (squared distance contribution of byte j to center i). */
#include <math.h>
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || wb[0] != 0x31 || wb[1] != 0x59 || wb[2] != 0x53 || wb[3] != 0x4E) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, m, C;
    float gamma;
    memcpy(&d, wb + 4, 4); memcpy(&m, wb + 8, 4); memcpy(&C, wb + 12, 4); memcpy(&gamma, wb + 16, 4);
    if (d < 1 || d > 65536 || m < 1 || m > 65536 || C < 1 || C > 256 || !(gamma >= 0.0f) ||
        nw != 20 + 4L * ((long)d * 256 * m + (long)m * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(wb + 20);
    const float *W2 = T + (long)d * 256 * m;
    const float *b2 = W2 + (long)m * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * (size_t)m);
    float *kv = malloc(sizeof(float) * (size_t)m);
    float *s = malloc(sizeof(float) * (size_t)C);
    if (!acc || !kv || !s) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int u = 0; u < m; u++) acc[u] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * m;
            for (int u = 0; u < m; u++) acc[u] += t[u];
        }
        for (int u = 0; u < m; u++) kv[u] = expf(-gamma * acc[u]);
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < m; u++) {
            float h = kv[u];
            const float *w = W2 + (long)u * C;
            for (int c = 0; c < C; c++) s[c] += h * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```