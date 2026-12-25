```hypothesis
Family: label-rbfnet — an RBF-prototype network. Per class, run deterministic k-means (kmeans++ init, fixed seed) on z-scored pixels to get ~6 prototypes; then fit a ridge readout on RBF activations exp(-||x-c||^2 / 2σ^2), with σ set to the mean distance of points to their centers. Inference is exactly table-lookup friendly: ||x-c||^2 = Σ_j (x_j^2 - 2 x_j c_j + c_j^2), so each pixel value indexes a precomputed per-prototype contribution — same trick as label-linear but with a nonlinear, localized basis, which should capture optdigits' class manifolds better than a global linear model and land near label-gbdt accuracy (~0.98) at near-label-linear cost (~5-10k Ir/item). The weights file is a fresh format (magic RBF1: d, M, C, 1/(2σ^2), table T[d][256][M], readout W[M][C], bias). Failure evidence: dev accuracy below label-linear (0.9613) or not clearly above 0.96 at comparable cost would show the RBF basis adds nothing over linear tables on this task.
```

```python
"""label-rbfnet: RBF-prototype network for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Per class: k-means (kmeans++ init) on z-scored pixels -> M prototypes. RBF activations
exp(-||x-c||^2/(2 sigma^2)) with sigma = mean point-to-center distance; ridge readout to classes.
Weights: magic 0x31464252, int32 d, M, C, float32 inv2s2; float32 T[d][256][M] where
T[j][v][u] = ((v-mu_j)/sd_j)^2 - 2 ((v-mu_j)/sd_j) c_ju + c_ju^2 (so table sum = ||x-c_u||^2);
then float32 W[M][C], b[C]."""
import json, os, struct, sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np

K_PER_CLASS, KMEANS_ITERS, LAM, SEED = 6, 25, 1e-2, 1
MAGIC = 0x31464252  # "RBF1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(P, K, rng):
    K = min(K, len(P))
    d2 = ((P - P[rng.integers(len(P))]) ** 2).sum(1)
    chosen = []
    for _ in range(K):
        s = d2.sum()
        i = int(rng.choice(len(P), p=d2 / s)) if s > 0 else int(rng.integers(len(P)))
        chosen.append(i)
        d2 = np.minimum(d2, ((P - P[i]) ** 2).sum(1))
    cent = P[chosen].copy()
    for _ in range(KMEANS_ITERS):
        lab = ((P[:, None, :] - cent[None, :, :]) ** 2).sum(-1).argmin(1)
        for k in range(K):
            m = lab == k
            if m.any():
                cent[k] = P[m].mean(0)
            else:
                cent[k] = P[rng.integers(len(P))]
    return cent


def main():
    card = json.load(open(sys.argv[1]))
    d, C = card["input"]["bytes"], card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    rng = np.random.default_rng(SEED)
    cents = np.concatenate([kmeans(Z[y == c], K_PER_CLASS, rng) for c in range(C)])
    M = len(cents)
    dist2 = ((Z[:, None, :] - cents[None, :, :]) ** 2).sum(-1)  # n x M
    own = np.concatenate([np.full((y == c).sum(), i) for c in range(C) for i in [0]][:0]) # placeholder
    # mean distance of each point to its own class's nearest prototype
    offs, s2, tot = [], [], 0
    start = 0
    for c in range(C):
        cnt = int((y == c).sum())
        offs.append((start, start + cnt if False else None))
        start += 0
    # simpler: recompute class boundaries
    idx_all, start = [], 0
    for c in range(C):
        idx = np.where(y == c)[0]
        dc = dist2[np.ix_(idx, np.arange(start, start + min(K_PER_CLASS, len(idx))) if False else np.arange(start, start + min(K_PER_CLASS, len(idx))))]
        s2.append(dc.min(1))
        start += min(K_PER_CLASS, len(idx))
    s2mean = np.concatenate(s2).mean()
    if s2mean <= 0:
        s2mean = 1.0
    inv2s2 = 1.0 / (2.0 * s2mean)
    F = np.exp(-dist2 * inv2s2)
    F = np.concatenate([F, np.ones((len(y), 1))], axis=1)
    Y = np.zeros((len(y), C)); Y[np.arange(len(y)), y] = 1.0
    A = F.T @ F + (LAM * len(y)) * np.eye(M + 1)
    Wb = np.linalg.solve(A, F.T @ Y)
    W, b = Wb[:-1], Wb[-1]
    cz = (cents - mu) / sd
    v = np.arange(256, dtype=np.float64)
    T = np.empty((d, 256, M), np.float64)
    for j in range(d):
        zj = (v - mu[j]) / sd[j]
        T[j] = (zj ** 2)[:, None] - 2.0 * zj[:, None] * cz[j][None, :] + (cz[j] ** 2)[None, :]
    out = struct.pack("<4if", MAGIC, d, M, C, inv2s2)
    out += T.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbfnet inference: ./infer weights.bin in.rec N
 * Each record is d bytes; output is one byte, the argmax class (first max wins).
 * Table T[j][v][u] sums to ||x-c_u||^2; activation exp(-dist2/(2 sigma^2)); linear readout. */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, M, C; float inv2s2;
    memcpy(&d, wb, 4); memcpy(&M, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&inv2s2, wb + 16, 4);
    if (d < 1 || M < 1 || C < 1 || C > 256 ||
        nw != 20 + 4L * ((long)d * 256 * M + (long)M * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(wb + 20);
    const float *W2 = T + (long)d * 256 * M;
    const float *b2 = W2 + (long)M * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * M), *h = malloc(sizeof(float) * M);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int u = 0; u < M; u++) acc[u] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * M;
            for (int u = 0; u < M; u++) acc[u] += t[u];
        }
        for (int u = 0; u < M; u++) {
            float a = acc[u] * inv2s2;
            if (a > 88.0f) a = 88.0f;
            h[u] = expf(-a);
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < M; u++) {
            float hu = h[u];
            const float *w = W2 + (long)u * C;
            for (int c = 0; c < C; c++) s[c] += hu * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```