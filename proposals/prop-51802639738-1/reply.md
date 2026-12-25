```hypothesis
Family: label-rbf — an RBF prototype network. k-means (k-means++ init, fixed seed) picks M=200 prototypes in the 64-d pixel space; features are exp(-||x-c||^2 / 2σ²); a softmax ridge-regression head is fit in closed form. σ and λ are chosen on the tuning split (last 20% of train.in in file order), then everything retrains on all of train. optdigits lives in well-separated small clusters, so local Gaussian prototypes should match boosted trees (~0.979) while inference is only M*d subtract/multiply-adds (~13k Ir/item, well under label-gbdt's 41.7k) plus a 200×10 dot. Centers are quantized to uint8 before fitting so train and C inference compute identical distances. Weights are 16-byte header + 1/(2σ²) + uint8 centers + float32 head; determinism comes from a fixed seed and closed-form solve (no SGD), so byte-identical weights are guaranteed. A result below ~0.975 dev with no cheap (σ, λ) fixing it would show the prototype basis is too coarse and the family does not work here.
```

```python
"""label-rbf: RBF prototype network for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, closed-form head)
M k-means prototypes (k-means++ init, seed 1) are quantized to uint8; features are
exp(-||x-c||^2 * inv2s2); a softmax/ridge head is fit exactly (no SGD). sigma and lambda are
picked on the tuning split (last 20% of train.in in file order), then refit on all of train.
Weights: int32 magic 0x52424631, d, M, C; float32 inv2s2; uint8 centers[d*M];
float32 W2[M*C], b2[C]."""
import json, struct, sys

import numpy as np

SEED, M, KMEANS_ITERS = 1, 200, 25
SIGMAS = [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 14.0]
LAMBDAS = [1e-2, 1e-1, 1.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dist2(X, C):
    # X: n x d, C: m x d (float64) -> n x m squared distances
    return (X * X).sum(1)[:, None] - 2.0 * (X @ C.T) + (C * C).sum(1)[None, :]


def kmeans(X, M, rng, iters):
    n, d = X.shape
    centers = np.empty((M, d))
    centers[0] = X[int(rng.integers(n))]
    d2min = dist2(X, centers[0:1])[:, 0]
    for m in range(1, M):
        s = d2min.sum()
        i = int(rng.choice(n)) if s <= 0 else int(rng.choice(n, p=d2min / s))
        centers[m] = X[i]
        d2min = np.minimum(d2min, dist2(X, centers[m:m + 1])[:, 0])
    for _ in range(iters):
        lab = dist2(X, centers).argmin(1)
        for m in range(M):
            mask = lab == m
            if mask.any():
                centers[m] = X[mask].mean(0)
            else:
                centers[m] = X[int(rng.integers(n))]
    return centers


def fit_eval(X, y, centers, inv2s2, lam, C):
    Z = np.exp(-dist2(X, centers) * inv2s2)
    Zb = np.hstack([Z, np.ones((len(Z), 1))])
    Y = np.eye(C)[y]
    A = Zb.T @ Zb + lam * np.eye(Zb.shape[1])
    W = np.linalg.solve(A, Zb.T @ Y)
    acc = float((Zb @ W).argmax(1).__eq__(y).mean())
    return W, acc


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    Xf = X.astype(np.float64)
    rng = np.random.default_rng(SEED)
    centers = kmeans(Xf, M, rng, KMEANS_ITERS)
    centers = np.clip(np.rint(centers), 0, 255).astype(np.uint8).astype(np.float64)
    # tuning split: last 20% of train.in in file order
    ns = n - n // 5
    best = (-1.0, SIGMAS[0], LAMBDAS[0])
    for s in SIGMAS:
        inv2s2 = 1.0 / (2.0 * s * s)
        for lam in LAMBDAS:
            _, acc = fit_eval(Xf[ns:], y[ns:], centers, inv2s2, lam, C)
            if acc > best[0]:
                best = (acc, s, lam)
    _, s, lam = best
    inv2s2 = np.float32(1.0 / (2.0 * s * s))
    W, _ = fit_eval(Xf, y, centers, inv2s2, lam, C)  # refit on all of train
    W2 = np.ascontiguousarray(W[:-1].T, dtype=np.float32)
    b2 = np.ascontiguousarray(W[-1], dtype=np.float32)
    out = struct.pack("<4i", 0x52424631, d, M, C)
    out += inv2s2.astype("<f4").tobytes()
    out += np.clip(np.rint(centers), 0, 255).astype(np.uint8).tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Header: int32 magic 0x52424631, d, M, C; float32 inv2s2; uint8 centers[d*M];
 * float32 W2[M*C], b2[C]. Score_m = b2 + sum_u h_u W2[u*C+c], h_u = expf(-d2_u * inv2s2).
 * Output: one byte per record, the argmax class (first max wins). */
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
    if (nw < 20 || wb[0] != 0x31 || wb[1] != 0x46 || wb[2] != 0x42 || wb[3] != 0x52) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, M, C;
    memcpy(&d, wb + 4, 4); memcpy(&M, wb + 8, 4); memcpy(&C, wb + 12, 4);
    float inv2s2; memcpy(&inv2s2, wb + 16, 4);
    if (d < 1 || M < 1 || C < 1 || C > 256 ||
        nw != 20L + (long)d * M + 4L * M * C + 4L * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const unsigned char *ctr = wb + 20;
    const float *W2 = (const float *)(ctr + (long)d * M);
    const float *b2 = W2 + (long)M * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *d2 = malloc(sizeof(float) * M);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int m = 0; m < M; m++) {
            float s = 0.0f;
            const unsigned char *c = ctr + (long)m * d;
            for (int j = 0; j < d; j++) {
                float e = (float)xi[j] - (float)c[j];
                s += e * e;
            }
            d2[m] = expf(-s * inv2s2);
        }
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int u = 0; u < M; u++) {
            float h = d2[u];
            if (h != 0.0f)
                for (int c = 0; c < C; c++) sc[c] += h * W2[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```