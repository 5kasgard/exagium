```hypothesis
label-rbf: Radial Basis Function network with K-means centers (K=40) and logistic regression output.
For 8x8 digit images, RBF centers capture prototypical stroke patterns; the non-linear RBF layer
should separate classes better than linear while staying cheaper than MLPs (no hidden-layer matmul).
If dev accuracy < 0.965 or inference cost > 8000 Ir/item, the family does not justify its complexity.
```
```python
"""label-rbf: RBF network for fixed-size byte items. Encodes ordinal bytes via z-score lookup tables.
K-means++ (seed 1) finds K=40 centers in encoded space. Sigma = median nearest-center distance.
Logistic regression on RBF features (Adam, lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Exports: magic 0x52424631, d, K, C; float32 T[d][256]; centers[K][d]; inv_2sigma2; W[K][C]; b[C]."""
import json, math, struct, sys

import numpy as np

K = 40
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
KMEANS_ITERS = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_pp(X, K, rng):
    n, d = X.shape
    centers = np.empty((K, d), dtype=np.float32)
    idx = rng.integers(n)
    centers[0] = X[idx]
    dist2 = np.full(n, np.inf, dtype=np.float32)
    for k in range(1, K):
        diff = X - centers[k - 1]
        d2 = (diff * diff).sum(axis=1)
        np.minimum(dist2, d2, out=dist2)
        probs = dist2 / dist2.sum()
        cum = np.cumsum(probs)
        r = rng.random()
        idx = np.searchsorted(cum, r)
        centers[k] = X[idx]
    return centers


def kmeans(X, centers, iters):
    n, d = X.shape
    K = centers.shape[0]
    for _ in range(iters):
        diff = X[:, None, :] - centers[None, :, :]  # (n, K, d)
        dist2 = (diff * diff).sum(axis=2)           # (n, K)
        assign = dist2.argmin(axis=1)               # (n,)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(K, dtype=np.int32)
        for i in range(n):
            k = assign[i]
            new_centers[k] += X[i]
            counts[k] += 1
        for k in range(K):
            if counts[k] > 0:
                centers[k] = new_centers[k] / counts[k]
    return centers


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Build per-byte encoding tables (same as label-linear)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X_bytes[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd).astype(np.float32))
        else:
            vals = np.unique(X_bytes[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    # Encode all training data
    Z = np.concatenate([E[X_bytes[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, d = Z.shape

    # K-means++ initialization then Lloyd
    centers = kmeans_pp(Z, K, rng)
    centers = kmeans(Z, centers, KMEANS_ITERS)

    # Sigma: median nearest-center distance
    center_diff = centers[:, None, :] - centers[None, :, :]
    center_dist2 = (center_diff * center_diff).sum(axis=2)
    np.fill_diagonal(center_dist2, np.inf)
    nearest_dist = np.sqrt(center_dist2.min(axis=1))
    sigma = float(np.median(nearest_dist))
    if sigma <= 0:
        sigma = 1.0
    inv_2sigma2 = 1.0 / (2.0 * sigma * sigma)

    # Compute RBF features for all training data
    Phi = np.empty((n, K), dtype=np.float32)
    for i in range(n):
        diff = Z[i] - centers
        dist2 = (diff * diff).sum(axis=1)
        Phi[i] = np.exp(-dist2 * inv_2sigma2)

    # Logistic regression on Phi (Adam)
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi, yy = Phi[idx], y[idx]
            logits = phi @ W + b
            g = softmax_grad(logits, yy)
            grads = [phi.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    # Magic, d, K, C
    out = struct.pack("<4i", 0x52424631, d, K, C)
    # Encoding tables T[d][256]
    for E in enc:
        out += E.astype("<f4").tobytes()
    # Centers [K][d]
    out += centers.astype("<f4").tobytes()
    # inv_2sigma2
    out += struct.pack("<f", inv_2sigma2)
    # W [K][C], b [C]
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d from weights). Output: one byte class index.
 * Weights format: magic 0x52424631, int32 d, K, C; float32 T[d][256]; centers[K][d];
 * float32 inv_2sigma2; W[K][C]; b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    if (nw < 16 || hd[0] != 0x52424631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *centers = T + (long)d * 256;
    const float *inv_2sigma2_ptr = centers + (long)K * d;
    float inv_2sigma2 = *inv_2sigma2_ptr;
    const float *W = inv_2sigma2_ptr + 1;
    const float *b = W + (long)K * C;

    long expected = 16 + 4L * ((long)d * 256 + (long)K * d + 1 + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Encode input bytes via lookup tables
        for (int j = 0; j < d; j++) {
            z[j] = T[(long)j * 256 + xi[j]];
        }

        // RBF activations
        for (int u = 0; u < K; u++) {
            const float *cu = centers + (long)u * d;
            float dist2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - cu[j];
                dist2 += diff * diff;
            }
            phi[u] = expf(-dist2 * inv_2sigma2);
        }

        // Linear output layer
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int u = 0; u < K; u++) {
            float phiu = phi[u];
            const float *wu = W + (long)u * C;
            for (int c = 0; c < C; c++) scores[c] += phiu * wu[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```