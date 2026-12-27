```hypothesis
Family: label-nyskrr — Nyström kernel ridge regression with an RBF kernel, exported so inference is additive per byte.
RBF-KRR was the best family ever measured on this task (0.9916) but cost 1.6M Ir/item from exact kernels; the Nyström
approximation with m k-means landmarks gives almost the same accuracy with a m×m solve instead of n×n. The squared
distance to the landmarks decomposes per byte (sum_j (x_j - l_jm)^2), so train.py writes per-byte tables of squared
differences (d x 256 x m float32) and infer.c just sums tables, takes m expf's, and does an m x C dot — about
64*m + m*C + m flops per item (m=128 -> ~10k Ir), well under label-gbdt's 41743. Landmark count, gamma and ridge
lambda are chosen on the card's tuning split (last 20% of train.in), then everything is refit on all of train with
fixed seed, so weights are byte-reproducible. Failure signature: if tuning accuracy stays near the linear baseline
(<0.965) or the tableized float32 inference drops more than ~0.5% from float64 training accuracy, the approximation
does not transfer and the family fails to beat label-gbdt.
```

```python
"""label-nyskrr: Nyström RBF kernel ridge regression for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
m k-means landmarks on the (tuning-selected) training data; ridge on exp(-gamma * ||x - landmark||^2) features plus
a bias column. Exported additively per byte so C inference is cheap: int32 magic 0x4E595331, d, m, C; float32 gamma;
float32 D2[d][256][m] (squared diff of byte value v to landmark k in pixel j); float32 alpha[m][C]; float32 bias[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, struct, sys

import numpy as np

MAGIC = 0x4E595331
SEED, KMEANS_ITERS = 1, 25
M_GRID = (64, 128, 256)
G_GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
L_GRID = (0.1, 1.0)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dist2(X, Ctr):
    d = (X * X).sum(1)[:, None] - 2.0 * (X @ Ctr.T) + (Ctr * Ctr).sum(1)[None, :]
    return np.maximum(d, 0.0)


def kmeans(X, m, rng):
    n = X.shape[0]
    centers = X[rng.choice(n, m, replace=False)].copy()
    x2 = (X * X).sum(1)
    for _ in range(KMEANS_ITERS):
        c2 = (centers * centers).sum(1)
        assign = np.argmin(x2[:, None] - 2.0 * (X @ centers.T) + c2[None, :], axis=1)
        for k in range(m):
            mask = assign == k
            centers[k] = X[mask].mean(0) if mask.any() else X[rng.integers(n)]
    return centers


def fit_alpha(Phi, y, C, lam):
    Y = np.zeros((len(y), C)); Y[np.arange(len(y)), y] = 1.0
    Pb = np.hstack([Phi, np.ones((len(y), 1))])
    reg = lam * np.eye(Pb.shape[1]); reg[-1, -1] = lam * 1e-3
    return np.linalg.solve(Pb.T @ Pb + reg, Pb.T @ Y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)

    # tuning split: last 20% of train.in in file order; settings chosen there only
    ntr = n - n // 5
    Xtr, ytr, Xtu, ytu = X[:ntr], y[:ntr], X[ntr:], y[ntr:]
    best = (-1.0, None)
    for m in M_GRID:
        centers = kmeans(Xtr, m, np.random.default_rng(SEED))
        Dtr, Dtu = dist2(Xtr, centers), dist2(Xtu, centers)
        for gi, g in enumerate(G_GRID):
            Phi_tr, Phi_tu = np.exp(-g * Dtr), np.exp(-g * Dtu)
            for lam in L_GRID:
                a = fit_alpha(Phi_tr, ytr, C, lam)
                acc = float(((Phi_tu @ np.vstack([a[:m], a[m:]]).T).argmax(1) == ytu).mean())
                if acc > best[0]:
                    best = (acc, (m, gi, lam))
    m, gi, lam = best[1]
    gamma = G_GRID[gi]

    # final fit on all of train with the chosen settings
    centers = kmeans(X, m, np.random.default_rng(SEED))
    Phi = np.exp(-gamma * dist2(X, centers))
    alpha = fit_alpha(Phi, y, C, lam)          # (m+1, C): last row is bias

    cf = centers.astype(np.float32)
    vals = np.arange(256, dtype=np.float32)
    T = np.empty((d, 256, m), np.float32)
    for j in range(d):
        T[j] = (vals[:, None] - cf[None, :, j]) ** 2
    out = (struct.pack("<4i", MAGIC, d, m, C) + struct.pack("<f", gamma)
           + T.astype("<f4").tobytes() + alpha[:m].astype("<f4").tobytes() + alpha[m].astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-nyskrr inference: ./infer weights.bin in.rec N
 * Weight format (see train.py): int32 magic 0x4E595331, d, m, C; float32 gamma; float32 D2[d][256][m];
 * float32 alpha[m][C]; float32 bias[C]. For each item: d2_k = sum_j D2[j][x_j][k], score_c = bias_c +
 * sum_k alpha_kc * expf(-gamma * d2_k); output argmax class (first max wins) as a 1-byte record. */
#include <math.h>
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
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x59 || wb[3] != 0x4E) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t hd0, d, m, C;
    memcpy(&hd0, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&m, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (d < 1 || d > 65536 || m < 1 || m > 65536 || C < 1 || C > 256 ||
        nw != 20L + 4L * ((long)d * 256 * m + (long)m * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *f = (const float *)(wb + 16);
    float gamma = f[0];
    const float *T = f + 1, *A = T + (long)d * 256 * m, *B = A + (long)m * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *d2 = malloc(sizeof(float) * (size_t)m), *s = malloc(sizeof(float) * (size_t)C);
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int u = 0; u < m; u++) d2[u] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *row = T + ((long)j * 256 + xi[j]) * m;
            for (int u = 0; u < m; u++) d2[u] += row[u];
        }
        for (int c = 0; c < C; c++) s[c] = B[c];
        for (int u = 0; u < m; u++) {
            float w = expf(-gamma * d2[u]);
            const float *a = A + (long)u * C;
            for (int c = 0; c < C; c++) s[c] += w * a[c];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```