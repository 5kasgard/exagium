```hypothesis
Family: label-poly (degree-2 polynomial logistic regression on z-scored pixels).
Why: Optdigits pixels are ordinal counts with local spatial correlations; quadratic terms capture stroke curvature and interactions that a linear model misses. The expanded feature space (2145 dimensions) is still small enough for fast exact inference (O(d^2) per item) and deterministic Adam training. The model adds non-linearity without hidden layers, keeping weights compact and inference branch-free.
Failure signal: Dev accuracy ≤ label-linear (0.9613) or instructions/item ≥ label-mlp16 (8686).
```
```python
"""Polynomial logistic regression (degree 2) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x504F4C59, d, C, degree, mean[d], std[d], W[expanded_dim][C] (float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
DEGREE = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def expand_poly(Z, d):
    """Z: (n, d) z-scored features. Return (n, 1 + d + d*(d+1)//2) with bias, linear, quadratic (i<=j)."""
    n = Z.shape[0]
    quad_dim = d * (d + 1) // 2
    exp_dim = 1 + d + quad_dim
    Phi = np.empty((n, exp_dim), dtype=np.float32)
    Phi[:, 0] = 1.0
    Phi[:, 1:1+d] = Z
    col = 1 + d
    for i in range(d):
        for j in range(i, d):
            Phi[:, col] = Z[:, i] * Z[:, j]
            col += 1
    return Phi

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Z-score per feature (ordinal only per card)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    # Polynomial expansion
    Phi = expand_poly(Z, d)
    n, exp_dim = Phi.shape

    # Split last 20% for validation (tuning split) to pick hyperparameters if desired.
    # We'll just use fixed hyperparameters as in label-linear.
    # Initialize weights
    W = (rng.uniform(-1, 1, (exp_dim, C)) * math.sqrt(6.0 / exp_dim)).astype(np.float32)
    b = np.zeros(C, np.float32)  # bias is included in Phi[:,0], so we can keep separate or fold in.
    # We'll keep separate bias for clarity; but Phi already has bias column. So we can set b=0 and let W[0] be bias.
    # Actually, we included bias in Phi, so we don't need separate b. We'll just use W.
    params = [W]
    state = [(np.zeros_like(W), np.zeros_like(W))]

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
            logits = phi @ W
            g = softmax_grad(logits, yy)
            grad = phi.T @ g + L2 * W
            t += 1
            m, v = state[0]
            m *= 0.9; m += 0.1 * grad
            v *= 0.999; v += 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x504F4C59  # "POLY"
    out = struct.pack("<4i", magic, d, C, DEGREE)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Polynomial logistic regression (degree 2) inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class (argmax). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x504F4C59) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], degree = hd[3];
    if (degree != 2) { fprintf(stderr, "unsupported degree\n"); return 3; }
    int quad_dim = d * (d + 1) / 2;
    int exp_dim = 1 + d + quad_dim;
    long expected = 16 + 4L * (2L * d + (long)exp_dim * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *W = sd + d;  // exp_dim * C row-major

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * exp_dim);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score and expand
        phi[0] = 1.0f;
        for (int j = 0; j < d; j++) {
            float z = (xi[j] - mu[j]) / sd[j];
            phi[1 + j] = z;
        }
        int col = 1 + d;
        for (int i1 = 0; i1 < d; i1++) {
            float zi = phi[1 + i1];
            for (int j1 = i1; j1 < d; j1++) {
                phi[col++] = zi * phi[1 + j1];
            }
        }

        // scores = phi^T W
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int f = 0; f < exp_dim; f++) {
            float ph = phi[f];
            if (ph == 0.0f) continue;
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += ph * wf[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```