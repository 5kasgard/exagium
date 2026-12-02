```hypothesis
Family: label-poly2 (degree-2 polynomial features + logistic regression).
Why: Optdigits pixels have strong local spatial correlations; pairwise products capture stroke intersections and loops that linear models miss. The 64 ordinal features expand to 2144 features (64 linear + 2080 quadratic), still small enough for fast exact Adam training and inference. We z-score each pixel using training statistics, then form all products (i≤j), then train a linear classifier with the same Adam recipe as label-linear.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```
```python
"""label-poly2: degree-2 polynomial features (all i≤j products) on z-scored pixels + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x504F4C59 ('POLY')
  int32  d=64
  int32  num_features=2144
  int32  C=10
  float32 pixel_mean[64]
  float32 pixel_std[64]  (0 replaced by 1)
  float32 W[num_features * C]  (row-major: feature major, then class)
  float32 b[C]
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C59  # 'POLY'
D = 64
NUM_FEAT = D + D * (D + 1) // 2  # 64 + 2080 = 2144


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def expand(X_norm):
    """X_norm: (n, 64) float32. Returns (n, 2144) float32 with linear then quadratic (i≤j)."""
    n = X_norm.shape[0]
    out = np.empty((n, NUM_FEAT), dtype=np.float32)
    out[:, :D] = X_norm
    col = D
    for i in range(D):
        xi = X_norm[:, i:i+1]
        for j in range(i, D):
            out[:, col] = (xi * X_norm[:, j]).ravel()
            col += 1
    return out


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    assert card["classes"] == 10

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-pixel z-score on full training set
    X_f = X_bytes.astype(np.float64)
    mean = X_f.mean(axis=0)
    std = X_f.std(axis=0)
    std[std == 0] = 1.0
    X_norm = ((X_f - mean) / std).astype(np.float32)

    # Expand to polynomial features
    Z = expand(X_norm)
    k = Z.shape[1]
    assert k == NUM_FEAT

    C = card["classes"]
    rng = np.random.default_rng(SEED)
    # Initialize weights (Xavier for linear part, smaller for quadratic)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (batch, C)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = bytearray()
    out += struct.pack("<4i", MAGIC, D, NUM_FEAT, C)
    out += np.asarray(mean, dtype=np.float32).tobytes()
    out += np.asarray(std, dtype=np.float32).tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixel counts 0..16). Output record: 1 byte (class 0..9).
 * Weights format (little-endian):
 *   uint32 magic=0x504F4C59
 *   int32 d=64, num_features=2144, C=10
 *   float32 mean[64], std[64]
 *   float32 W[num_features * C] (row-major)
 *   float32 b[C]
 */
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
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x504F4C59) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], num_feat = (int)hd[2], C = (int)hd[3];
    if (d != 64 || num_feat != 2144 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (64 + 64 + (long)num_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + 64;
    const float *W = std + 64;
    const float *b = W + (long)num_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = (float *)malloc(num_feat * sizeof(float));
    float *scores = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize pixels
        float norm[64];
        for (int j = 0; j < 64; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Linear features
        int idx = 0;
        for (int j = 0; j < 64; j++) feat[idx++] = norm[j];
        // Quadratic features i<=j
        for (int i1 = 0; i1 < 64; i1++) {
            for (int i2 = i1; i2 < 64; i2++) {
                feat[idx++] = norm[i1] * norm[i2];
            }
        }
        if (idx != num_feat) { fprintf(stderr, "feature count mismatch\n"); return 3; }

        // scores = feat * W + b
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < num_feat; f++) {
            float fv = feat[f];
            if (fv == 0.0f) continue;
            const float *wrow = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += fv * wrow[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(feat); free(scores);
    if (x) free(x);
    free(wb);
    return 0;
}
```