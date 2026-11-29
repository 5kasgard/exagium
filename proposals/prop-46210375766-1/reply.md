```hypothesis
Family: label-poly2 – a low-rank degree-2 polynomial classifier.
Why: optdigits pixels are ordinal (0..16) and local pairwise interactions (strokes) matter.
A rank-r factorization (x^T F F^T x) captures quadratic effects with O(d*r) params.
With r=16 we add ~1k params over linear, still far cheaper than mlp16.
Failure if dev accuracy ≤ 0.9613 (label-linear) or CPU cost ≥ label-mlp16 (8685 Ir/item).
```

```python
"""label-poly2: low-rank polynomial classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Model: score_c = b_c + sum_j W_{c,j} x_j + sum_{l=1}^r V_{c,l} (sum_j F_{j,l} x_j)^2
where x_j = (byte_j - mu_j)/sd_j. Trained with Adam on cross-entropy + L2.
Weights format (little-endian):
  int32 magic=0x504F4C59, d, r, C
  float32 mu[d], sd[d]
  float32 F[d*r], W[C*d], V[C*r], b[C]"""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
R = 16
SEED = 1
LR = 0.03
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]

    # Use all training data (no held-out tuning for hyperparameters; they are fixed)
    X = X_bytes.astype(np.float64)
    # Standardize per feature
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    X = (X - mu) / sd

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    F = (rng.normal(0, 0.01, (d, R))).astype(np.float32)
    W = (rng.normal(0, 0.01, (C, d))).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, R))).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [F, W, V, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx].astype(np.float32)  # (B, d)
            yy = y[idx]

            # Forward
            # linear part: x @ W.T  (B, C)
            lin = x @ W.T
            # quadratic part: (x @ F)^2 @ V.T
            proj = x @ F  # (B, R)
            quad_feat = proj * proj  # (B, R)
            quad = quad_feat @ V.T  # (B, C)
            logits = lin + quad + b  # (B, C)

            # Softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # (B, C)

            # Gradients
            # dL/dW = grad_logits.T @ x + L2 * W
            grad_W = grad_logits.T @ x + L2 * W
            # dL/db = grad_logits.sum(0)
            grad_b = grad_logits.sum(axis=0)
            # dL/dV = grad_logits.T @ quad_feat + L2 * V
            grad_V = grad_logits.T @ quad_feat + L2 * V
            # dL/dF: chain rule through proj
            # dL/dproj = 2 * proj * (grad_logits @ V)  (B, R)
            dL_dproj = 2.0 * proj * (grad_logits @ V)
            grad_F = dL_dproj.T @ x + L2 * F

            grads = [grad_F, grad_W, grad_V, grad_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, r, C
    out = struct.pack("<4i", 0x504F4C59, d, R, C)
    # mu, sd (float32)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    # F (d*R), W (C*d), V (C*R), b (C)
    out += F.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts). Output: 1 byte class index.
 * Weights format (little-endian):
 *   int32 magic=0x504F4C59, d, r, C
 *   float32 mu[d], sd[d]
 *   float32 F[d*r], W[C*d], V[C*r], b[C] */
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
    int d = hd[1], r = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || r < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected weight size: 16 + 4*(d + d + d*r + C*d + C*r + C)
    long expected = 16 + 4L * (2L * d + (long)d * r + (long)C * d + (long)C * r + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    float *mu = (float *)(hd + 4);
    float *sd = mu + d;
    float *F = sd + d;
    float *W = F + (long)d * r;
    float *V = W + (long)C * d;
    float *b = V + (long)C * r;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_std = malloc(sizeof(float) * d);
    float *proj = malloc(sizeof(float) * r);
    float *quad = malloc(sizeof(float) * r);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Standardize
        for (int j = 0; j < d; j++) {
            x_std[j] = (xi[j] - mu[j]) / sd[j];
        }

        // Linear part: scores = b + x_std @ W^T
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            float xj = x_std[j];
            for (int c = 0; c < C; c++) scores[c] += xj * W[(long)c * d + j];
        }

        // Quadratic part: proj = x_std @ F, quad = proj^2, scores += quad @ V^T
        for (int l = 0; l < r; l++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += x_std[j] * F[(long)j * r + l];
            proj[l] = sum;
            quad[l] = sum * sum;
        }
        for (int l = 0; l < r; l++) {
            float q = quad[l];
            for (int c = 0; c < C; c++) scores[c] += q * V[(long)c * r + l];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```