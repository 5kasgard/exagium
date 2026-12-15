```hypothesis
Family: label-rbf (RBF network with k-means centers). Optdigits 8x8 pixels have local structure that linear per-pixel models miss; RBF captures similarity to prototypes. Train: k-means (k=80) on all pixels, fixed gamma=0.05, then linear Adam on RBF features (same recipe as label-linear). Inference: 80*64=5120 FMA for distances + 80*10=800 for output. Expect >0.965 accuracy at ~6000 Ir/item. Fails if accuracy ≤0.9613 or Ir/item ≥8000.
```
```python
"""label-rbf: RBF network with k-means centers for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x52424631, d, M, C, gamma; float32 centers[M][d], W[M][C], b[C]."""
import json, math, struct, sys

import numpy as np

M = 80          # number of RBF centers
GAMMA = 0.05    # RBF width
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, k, rng, max_iter=100):
    n, d = X.shape
    # k-means++ init
    centers = np.empty((k, d), dtype=np.float32)
    idx = rng.integers(n)
    centers[0] = X[idx]
    for i in range(1, k):
        dist2 = np.min(np.sum((X[:, None] - centers[:i]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centers[i] = X[idx]
    # Lloyd iterations
    for _ in range(max_iter):
        dist2 = np.sum((X[:, None] - centers) ** 2, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(k, dtype=np.int32)
        for j in range(n):
            c = assign[j]
            new_centers[c] += X[j]
            counts[c] += 1
        for c in range(k):
            if counts[c] > 0:
                new_centers[c] /= counts[c]
            else:
                # reassign empty cluster to random point
                new_centers[c] = X[rng.integers(n)]
        if np.allclose(centers, new_centers):
            break
        centers = new_centers
    return centers.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Standardize features for k-means (helps with 0..16 range)
    Xf = X.astype(np.float32)
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    sd[sd == 0] = 1.0
    X_std = (Xf - mu) / sd

    # Learn RBF centers via k-means
    centers = kmeans(X_std, M, rng)

    # Compute RBF features: exp(-gamma * ||x - c||^2)
    # Vectorized: (n, M)
    diff = X_std[:, None, :] - centers[None, :, :]  # (n, M, d)
    dist2 = np.sum(diff * diff, axis=2)             # (n, M)
    Phi = np.exp(-GAMMA * dist2).astype(np.float32) # (n, M)

    # Linear layer on top of RBF features (same Adam as label-linear)
    W = (rng.uniform(-1, 1, (M, C)) * math.sqrt(6.0 / M)).astype(np.float32)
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

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / X.shape[0]))):
        order = rng.permutation(X.shape[0])
        for s in range(0, X.shape[0], BATCH):
            idx = order[s:s + BATCH]
            phi, yy = Phi[idx], y[idx]
            logits = phi @ W + b
            g = softmax_grad(logits, yy)
            grad_W = phi.T @ g + L2 * W
            grad_b = g.sum(0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: magic, d, M, C, gamma, centers[M*d], W[M*C], b[C]
    # Also store mu, sd for input standardization in inference
    out = struct.pack("<5i1f", 0x52424631, d, M, C, 0, GAMMA)  # 5th int reserved (was H)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += centers.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbf: ./infer weights.bin in.rec N
 * RBF network with k-means centers. Input: d bytes (0..255). Output: 1 byte class.
 * Weights format: magic(0x52424631), d, M, C, reserved, gamma; float32 mu[d], sd[d], centers[M][d], W[M][C], b[C]. */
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
    if (nw < 24 || hd[0] != 0x52424631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], M = hd[2], C = hd[3];
    float gamma = *(float *)(hd + 5);
    if (C < 1 || C > 256 || d < 1 || M < 1 ||
        nw != 24 + 4L * ((long)d * 2 + (long)M * d + (long)M * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 6);
    const float *sd = mu + d;
    const float *centers = sd + d;
    const float *W = centers + (long)M * d;
    const float *b = W + (long)M * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * M);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Standardize and compute RBF activations
        for (int m = 0; m < M; m++) {
            float dist2 = 0.0f;
            const float *c = centers + (long)m * d;
            for (int j = 0; j < d; j++) {
                float xj = (xi[j] - mu[j]) / sd[j];
                float diff = xj - c[j];
                dist2 += diff * diff;
            }
            phi[m] = expf(-gamma * dist2);
        }

        // Linear output layer
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int m = 0; m < M; m++) {
            float pm = phi[m];
            const float *wm = W + (long)m * C;
            for (int c = 0; c < C; c++) scores[c] += pm * wm[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```