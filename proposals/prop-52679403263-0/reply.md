```hypothesis
Family: label-diff-linear. Anomalies (spike, level shift, frequency change) produce sharp signatures in first/second differences of the sinusoidal signal, while the sinusoid itself becomes a smooth cosine. A linear model on 125 difference features (63 first + 62 second) with per-feature z-scoring should detect anomalies more accurately than raw byte linear. If dev accuracy does not exceed label-linear by at least 1%, the hypothesis fails.
```
```python
"""label-diff-linear: linear model on first/second differences of 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Exports: magic 0x4449464C, int32 D, float32 mean[D], std[D], w[D], b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    n, d = X_bytes.shape
    assert d == 64

    # Compute features: first differences (63) and second differences (62)
    X = X_bytes.astype(np.float64)
    diff1 = X[:, 1:] - X[:, :-1]                 # (n, 63)
    diff2 = diff1[:, 1:] - diff1[:, :-1]         # (n, 62)
    Z = np.concatenate([diff1, diff2], axis=1)   # (n, 125)
    D = Z.shape[1]

    # Per-feature z-scoring
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std
    Z = Z.astype(np.float32)

    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Binary logistic regression: single weight vector and bias
    w = (rng.uniform(-1, 1, D) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(1, np.float32)
    params = [w, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sigmoid_grad(scores, yy):
        # scores shape (batch,), yy shape (batch,)
        p = 1.0 / (1.0 + np.exp(-scores))
        g = p - yy
        return g.astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ w + b
            g = sigmoid_grad(scores, yy)
            grad_w = z.T @ g + L2 * w
            grad_b = g.sum()
            grads = [grad_w, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    out = struct.pack("<2i", 0x4449464C, D)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x4449464C, int32 D, float32 mean[D], std[D], w[D], b. */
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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    int32_t D = wb[4] | wb[5] << 8 | wb[6] << 16 | (uint32_t)wb[7] << 24;
    if (magic != 0x4449464C || D != 125) { fprintf(stderr, "bad weights magic or D\n"); return 3; }
    long expected = 8 + 4L * D * 4;  // mean, std, w, b
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(wb + 8);
    const float *std  = mean + D;
    const float *w    = std + D;
    const float *b    = w + D;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // First differences (63)
        for (int j = 0; j < 63; j++) {
            feat[j] = (float)(xi[j + 1] - xi[j]);
        }
        // Second differences (62)
        for (int j = 0; j < 62; j++) {
            feat[63 + j] = feat[j + 1] - feat[j];
        }

        // Normalize and dot product
        float score = b[0];
        for (int j = 0; j < D; j++) {
            float z = (feat[j] - mean[j]) / std[j];
            score += z * w[j];
        }

        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```