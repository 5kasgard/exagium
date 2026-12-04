```hypothesis
Family: label-rff (Random Fourier Features). 
Why: Optdigits is a classic benchmark where RBF-kernel SVMs reach ~98% accuracy. RFF approximates the RBF kernel with an explicit finite-dimensional feature map (cosine of random projections), enabling a fast linear model on top. With 256 features we expect >97% dev accuracy, beating label-linear (96.1%) at moderate CPU cost (~20k ops/item). 
Failure signal: dev accuracy < 96.5% or inference cost > 100k Ir/item.
```

```python
"""label-rff: Random Fourier Features + linear classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: per-byte z-score (ordinal). RFF map: phi(x) = sqrt(2/D) * cos(W^T x_norm + b).
Linear classifier trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Weights format: magic(0x52464631), d, D, C; float32 mean[d], std[d], W[d*D], b[D], V[D*C], c[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, not tuned on dev)
D = 256          # number of random Fourier features
GAMMA = 0.1      # RBF kernel bandwidth parameter (std of normal for W)
SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 10

    rng = np.random.default_rng(SEED)

    # Per-pixel z-score (all ordinal)
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std

    # Random Fourier Features: W ~ N(0, gamma^2), b ~ Uniform(0, 2π)
    W = (rng.normal(0, GAMMA, (d, D))).astype(np.float32)
    b = (rng.uniform(0, 2 * math.pi, D)).astype(np.float32)
    scale = math.sqrt(2.0 / D)

    # Compute features for all training data
    Phi = np.cos(X_norm @ W + b) * scale   # (n, D) float32
    n, D_ = Phi.shape
    assert D_ == D

    # Linear classifier on Phi: weights V (D x C), bias c (C)
    V = np.zeros((D, C), np.float32)
    c = np.zeros(C, np.float32)
    params = [V, c]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi, yy = Phi[idx], y[idx]
            logits = phi @ V + c
            g = softmax_grad(logits, yy)
            grad_V = phi.T @ g + L2 * V
            grad_c = g.sum(0)
            grads = [grad_V, grad_c]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, D, C
    header = struct.pack("<4i", 0x52464631, d, D, C)
    body = (
        mean.astype(np.float32).tobytes() +
        std.astype(np.float32).tobytes() +
        W.tobytes() +
        b.tobytes() +
        V.tobytes() +
        c.tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0..9).
 * Weights format: int32 magic(0x52464631), d, D, C; float32 mean[d], std[d], W[d*D], b[D], V[D*C], c[C]. */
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
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 64 || C != 10 || D <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected_floats = 2L*d + (long)d*D + D + (long)D*C + C;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *b    = W + (long)d * D;
    const float *V    = b + D;
    const float *c    = V + (long)D * C;

    float scale = sqrtf(2.0f / D);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * D);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // random Fourier features: phi = cos(W^T x_norm + b) * scale
        for (int kk = 0; kk < D; kk++) {
            float sum = b[kk];
            for (int j = 0; j < d; j++) {
                sum += x_norm[j] * W[(long)j * D + kk];
            }
            phi[kk] = cosf(sum) * scale;
        }

        // linear classifier
        for (int cl = 0; cl < C; cl++) {
            float s = c[cl];
            for (int kk = 0; kk < D; kk++) {
                s += phi[kk] * V[(long)kk * C + cl];
            }
            score[cl] = s;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) {
            if (score[cl] > score[best]) best = (unsigned char)cl;
        }
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(phi); free(score);
    if (x) free(x);
    return 0;
}
```