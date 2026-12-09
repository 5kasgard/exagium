```hypothesis
Family: label-poly2 (degree-2 polynomial logistic regression).  
Why: The 8×8 digit pixels have strong local correlations; quadratic terms capture pairwise interactions that a linear model misses, boosting accuracy. The feature count (2145) is small enough for fast C inference while remaining far cheaper than kNN or GBDT.  
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or instruction count per item exceeding label-mlp16 (≈8700 Ir/item).
```

```python
"""label-poly2: degree-2 polynomial logistic regression for fixed-size byte items.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format: magic 0x504F4C59, d, C, degree=2; float32 mean[d], std[d], coef[C][num_features]
num_features = 1 + d + d*(d+1)//2 (bias, linear, quadratic i<=j)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-2, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # z-score per feature (ordinal)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd  # (n, d)

    # polynomial features: bias, linear, quadratic (i<=j)
    n = Z.shape[0]
    n_quad = d * (d + 1) // 2
    n_feat = 1 + d + n_quad
    Phi = np.empty((n, n_feat), dtype=np.float32)
    Phi[:, 0] = 1.0
    Phi[:, 1:1+d] = Z
    col = 1 + d
    for i in range(d):
        for j in range(i, d):
            Phi[:, col] = Z[:, i] * Z[:, j]
            col += 1

    # multi-class logistic regression with Adam
    W = (rng.uniform(-1, 1, (n_feat, C)) * math.sqrt(6.0 / n_feat)).astype(np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = Phi[idx], y[idx]
            # forward
            S = Xb @ W  # (B, C)
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yb)), yb] -= 1.0
            grad = (Xb.T @ P / len(yb)).astype(np.float32) + L2 * W
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x504F4C59  # 'POLY'
    header = struct.pack("<4i", magic, d, C, 2)
    body = mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class (argmax).
 * Weights format: magic 0x504F4C59, d, C, degree=2; float32 mean[d], std[d], coef[C][num_features]
 * num_features = 1 + d + d*(d+1)/2. */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x504F4C59) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], degree = hd[3];
    if (degree != 2 || d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    int n_quad = d * (d + 1) / 2;
    int n_feat = 1 + d + n_quad;
    long expected = 16 + (long)d * 4 * 2 + (long)C * n_feat * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *coef = std + d;  // [C][n_feat]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * n_feat);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // build phi: bias, linear, quadratic
        phi[0] = 1.0f;
        for (int j = 0; j < d; j++) {
            float z = (xi[j] - mean[j]) / std[j];
            phi[1 + j] = z;
        }
        int idx = 1 + d;
        for (int u = 0; u < d; u++) {
            float zu = phi[1 + u];
            for (int v = u; v < d; v++) {
                phi[idx++] = zu * phi[1 + v];
            }
        }

        // compute scores
        for (int c = 0; c < C; c++) {
            const float *w = coef + (long)c * n_feat;
            float s = 0.0f;
            for (int f = 0; f < n_feat; f++) s += w[f] * phi[f];
            score[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```