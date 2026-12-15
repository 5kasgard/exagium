```hypothesis
Family: label-rbf (RBF network with k-means centers + logistic regression).
Why: Optdigits pixels have spatial correlations that linear models miss; RBF networks capture local nonlinearities with few centers. Fixed k-means (seed=1) and ridge-logistic on top are deterministic, fast to train, and inference is just distance calculations + exp + linear layer.
Failure signal: dev accuracy < 0.965 or Ir/item > 12000 (slower than label-mlp16 without accuracy gain).
```
```python
"""label-rbf: RBF network with k-means centers and logistic regression output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x52424631, d, K, C; float32 mean[d], std[d], centers[K*d], gamma, W[K*C], b[C]."""
import json, math, struct, sys

import numpy as np

K = 15
GAMMA = 0.1
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
KM_ITERS = 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(Z, K, rng, max_iter=KM_ITERS):
    n, d = Z.shape
    idx = rng.choice(n, K, replace=False)
    centers = Z[idx].copy()
    for _ in range(max_iter):
        # Assign
        diff = Z[:, None, :] - centers[None, :, :]  # (n, K, d)
        dist2 = np.sum(diff * diff, axis=2)
        assign = np.argmin(dist2, axis=1)
        # Update
        new_centers = np.zeros_like(centers)
        counts = np.zeros(K, np.int32)
        np.add.at(new_centers, assign, Z)
        np.add.at(counts, assign, 1)
        mask = counts > 0
        new_centers[mask] /= counts[mask, None]
        # Re-initialize empty clusters randomly
        empty = ~mask
        if empty.any():
            new_idx = rng.choice(n, empty.sum(), replace=False)
            new_centers[empty] = Z[new_idx]
        if np.allclose(centers, new_centers):
            centers = new_centers
            break
        centers = new_centers
    return centers


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Per-pixel z-scoring
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    # K-means centers in z-space
    centers = kmeans(Z, K, rng).astype(np.float32)  # (K, d)

    # RBF features
    diff = Z[:, None, :] - centers[None, :, :]  # (n, K, d)
    dist2 = np.sum(diff * diff, axis=2)  # (n, K)
    Phi = np.exp(-GAMMA * dist2).astype(np.float32)  # (n, K)

    # Logistic regression on Phi with Adam
    n, k = Phi.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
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
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", 0x52424631, d, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += centers.astype("<f4").tobytes()
    out += struct.pack("<f", GAMMA)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax).
 * Weights: magic, d, K, C; mean[d], std[d], centers[K*d], gamma, W[K*C], b[C] (all float32 LE). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52424631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d < 1 || K < 1 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    const float *f = (const float *)(hd + 4);
    const float *mean = f;
    const float *std = mean + d;
    const float *centers = std + d;
    const float *gamma_ptr = centers + (long)K * d;
    const float *W = gamma_ptr + 1;
    const float *b = W + (long)K * C;
    long expected_floats = 2L * d + (long)K * d + 1 + (long)K * C + C;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    float gamma = *gamma_ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);
    unsigned char *xin = malloc(d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *rec = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(xin, rec, d);
        // z-score
        for (int j = 0; j < d; j++) z[j] = (xin[j] - mean[j]) / std[j];
        // RBF features
        for (int u = 0; u < K; u++) {
            float sum = 0.0f;
            const float *c = centers + (long)u * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - c[j];
                sum += diff * diff;
            }
            phi[u] = expf(-gamma * sum);
        }
        // Linear layer
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int u = 0; u < K; u++) {
            float ph = phi[u];
            const float *wu = W + (long)u * C;
            for (int c = 0; c < C; c++) scores[c] += ph * wu[c];
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```