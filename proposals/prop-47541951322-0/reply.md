```hypothesis
Family: label-rbf (RBF network with k-means centers and linear output).
Why: Optdigits pixels are ordinal counts 0-16; a small set of RBF centers (50) captures non-linear class boundaries better than a linear model while keeping inference fast (50*64 distances + 50*10 dot products). Fixed-seed k-means + Adam on RBF features is deterministic and fits the 20-min/8-GiB budget.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```

```python
"""label-rbf: RBF network with k-means centers and linear output.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Encoding: per-pixel z-score (ordinal). K=50 centers via k-means (fixed seed).
RBF features: exp(-gamma * ||x - c||^2) with gamma=0.01.
Linear output trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs up to 100).
Weights format: magic 0x52424631, d, K, C; float32 mu[d], sd[d], gamma, centers[K][d], W[K][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 50
GAMMA = 0.01
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng, max_iter=100):
    n, d = X.shape
    # k-means++ initialization
    centers = np.empty((K, d), dtype=np.float32)
    idx = rng.integers(n)
    centers[0] = X[idx]
    for k in range(1, K):
        dist2 = np.min(np.sum((X[:, None] - centers[:k]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centers[k] = X[idx]
    for _ in range(max_iter):
        dist2 = np.sum((X[:, None] - centers) ** 2, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_centers = np.array([X[assign == k].mean(axis=0) if np.any(assign == k) else centers[k] for k in range(K)])
        if np.allclose(centers, new_centers):
            break
        centers = new_centers
    return centers.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # per-pixel z-score (all ordinal)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    # k-means centers
    centers = kmeans(Z, K, rng)

    # RBF features
    def rbf_features(Z):
        # Z: n x d, centers: K x d -> n x K
        diff = Z[:, None, :] - centers[None, :, :]  # n x K x d
        dist2 = np.sum(diff * diff, axis=2)
        return np.exp(-GAMMA * dist2).astype(np.float32)

    Phi = rbf_features(Z)
    n, K_ = Phi.shape

    # Linear output weights
    W = (rng.uniform(-1, 1, (K_, C)) * math.sqrt(6.0 / K_)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi, yy = Phi[idx], y[idx]
            scores = phi @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            gW = phi.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    # magic, d, K, C
    out = struct.pack("<4i", 0x52424631, d, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += struct.pack("<f", GAMMA)
    out += centers.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte class index.
 * Weights format (little-endian):
 *   int32 magic=0x52424631, d, K, C
 *   float32 mu[d], sd[d], gamma
 *   float32 centers[K][d]
 *   float32 W[K][C], b[C] */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wb;
    if (nw < 16 || hdr[0] != 0x52424631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], K = hdr[2], C = hdr[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }

    size_t offset = 16;
    float *mu = (float *)(wb + offset); offset += d * sizeof(float);
    float *sd = (float *)(wb + offset); offset += d * sizeof(float);
    float gamma = *(float *)(wb + offset); offset += sizeof(float);
    float *centers = (float *)(wb + offset); offset += (size_t)K * d * sizeof(float);
    float *W = (float *)(wb + offset); offset += (size_t)K * C * sizeof(float);
    float *b = (float *)(wb + offset); offset += C * sizeof(float);
    if (offset != (size_t)nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *phi = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) / sd[j];
        }

        // RBF features
        for (int c = 0; c < K; c++) {
            float dist2 = 0.0f;
            const float *cen = centers + (size_t)c * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - cen[j];
                dist2 += diff * diff;
            }
            phi[c] = expf(-gamma * dist2);
        }

        // linear output
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int u = 0; u < K; u++) {
            float ph = phi[u];
            const float *wu = W + (size_t)u * C;
            for (int c = 0; c < C; c++) scores[c] += ph * wu[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```