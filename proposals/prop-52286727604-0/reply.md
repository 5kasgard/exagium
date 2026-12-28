```hypothesis
Family: label-rbfn — an RBF network: k-means prototypes over the raw 64-dim pixel vectors, Gaussian similarities
f_i(x)=exp(-gamma*||x-p_i||^2) to K=256 prototypes, and a ridge-regression head onto the one-hot classes (plus bias).
Why it should do well: optdigits classes are compact manifolds that k-means prototypes cover well; the historically
best-scoring family here was kernel ridge (0.9916) but at ~1.6M Ir/item because it distances against every training
point. Distancing against only 256 data-chosen prototypes keeps most of the kernel's smoothness while making inference
O(K*d) ~= 16k multiplies, well under label-gbdt's 41743 Ir/item, so it should land near 0.98-0.99 accuracy at roughly
half of gbdt's cost. gamma and the ridge lambda are chosen on the tuning split (last 20% of train.in), then refit on
all of train; k-means and the solve are seeded and single-threaded, so weights are byte-reproducible.
What would show it does not: dev accuracy at or below 0.9791 (gbdt) or inference cost at or above gbdt's, e.g. if
256 prototypes under-cover the digit manifolds and the ridge head underfits the same items gbdt gets right.
```

```python
"""label-rbfn: RBF network (k-means prototypes + Gaussian similarities + ridge head) for label tasks
with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, single thread, deterministic)
Settings (sigma scale, ridge lambda) are chosen on the tuning split = last 20% of train.in in file order,
then the head is refit on all of train. Weights format: int32 magic 0x31464252 ('RBF1'), d, K, C;
float32 gamma; float32 P[K][d] (prototypes); float32 Wh[(K+1)][C] (ridge weights, last row = bias)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, struct, sys

import numpy as np

K = 256
SEED, KM_ITERS = 1, 25
SCALES = [0.5, 1.0, 2.0]
LAMBDAS = [1e-2, 1e-1, 1.0, 10.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dist2_matrix(A, B):
    # squared euclidean distances, (len(A), len(B))
    aa = (A * A).sum(1)[:, None]
    bb = (B * B).sum(1)[None, :]
    d2 = aa + bb - 2.0 * (A @ B.T)
    return np.maximum(d2, 0.0)


def kmeans_pp_init(X, k, rng):
    n = len(X)
    chosen = [int(rng.integers(n))]
    d2 = dist2_matrix(X, X[chosen])[:, 0]
    for _ in range(k - 1):
        tot = d2.sum()
        if tot <= 0:
            chosen.append(int(rng.integers(n)))
        else:
            chosen.append(int(rng.searchsorted(np.cumsum(d2) / tot, rng.random())))
        d2 = np.minimum(d2, dist2_matrix(X, X[chosen[-1]])[:, 0])
    return X[np.array(chosen)].copy()


def kmeans(X, k, rng):
    C = kmeans_pp_init(X, k, rng)
    for _ in range(KM_ITERS):
        lab = dist2_matrix(X, C).argmin(1)
        new = C.copy()
        for j in range(k):
            m = lab == j
            if m.any():
                new[j] = X[m].mean(0)
            else:  # empty cluster: take the point farthest from its center
                new[j] = X[int(dist2_matrix(X, C).min(1).argmax())]
        if np.allclose(new, C):
            C = new
            break
        C = new
    return C


def feats(X, P, gamma):
    return np.exp(-gamma * dist2_matrix(X, P))


def fit_ridge(F, Y, lam):
    k1 = F.shape[1]
    return np.linalg.solve(F.T @ F + lam * np.eye(k1), F.T @ Y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    rng = np.random.default_rng(SEED)
    k = min(K, n)
    P = kmeans(X, k, rng)
    # bandwidth: median distance from each point to its nearest prototype
    sig0 = float(np.median(dist2_matrix(X, P).min(1)))
    sig0 = max(np.sqrt(sig0), 1e-6)
    ntr = n - n // 5  # tuning split = last 20% in file order
    Xtr, Xval, Ytr, yval = X[:ntr], X[ntr:], Y[:ntr], y[ntr:]
    best = (-1.0, SCALES[0], LAMBDAS[0])
    for s in SCALES:
        g = 1.0 / (2.0 * (s * sig0) ** 2)
        Ftr = np.concatenate([feats(Xtr, P, g), np.ones((ntr, 1))], axis=1)
        Fval = np.concatenate([feats(Xval, P, g), np.ones((len(Xval), 1))], axis=1)
        for lam in LAMBDAS:
            Wh = fit_ridge(Ftr, Ytr, lam)
            acc = float((Fval @ Wh).argmax(1) == yval).mean() if False else float(((Fval @ Wh).argmax(1) == yval).mean())
            if acc > best[0] + 1e-12:
                best = (acc, s, lam)
    _, s, lam = best
    g = 1.0 / (2.0 * (s * sig0) ** 2)
    F = np.concatenate([feats(X, P, g), np.ones((n, 1))], axis=1)
    Wh = fit_ridge(F, Y, lam)
    out = (struct.pack("<4i", 0x31464252, d, k, C)
           + struct.pack("<f", g)
           + P.astype("<f4").tobytes()
           + Wh.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbfn: RBF network inference. ./infer weights.bin in.rec N
 * Weights: int32 magic 0x31464252, d, K, C; float32 gamma; float32 P[K][d]; float32 Wh[(K+1)][C].
 * Score_c = sum_i Wh[i][c] * exp(-gamma * ||x - P_i||^2) + Wh[K][c]. Output one byte, argmax (first max wins). */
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
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "RBF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, K, C;
    memcpy(&d, wb + 4, 4); memcpy(&K, wb + 8, 4); memcpy(&C, wb + 12, 4);
    float gamma; memcpy(&gamma, wb + 16, 4);
    if (d < 1 || K < 1 || C < 1 || C > 256 || gamma < 0.0f ||
        nw != 20 + 4L * ((long)K * d + (long)(K + 1) * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *P = (const float *)(wb + 20);
    const float *Wh = P + (long)K * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * C);
    if (!s) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = Wh[(long)K * C + c];
        for (int j = 0; j < K; j++) {
            const float *p = P + (long)j * d;
            float d2 = 0.0f;
            for (int t = 0; t < d; t++) { float e = (float)xi[t] - p[t]; d2 += e * e; }
            float f = expf(-gamma * d2);
            const float *w = Wh + (long)j * C;
            for (int c = 0; c < C; c++) s[c] += f * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```