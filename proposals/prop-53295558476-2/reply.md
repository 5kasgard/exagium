```hypothesis
The anomaly task involves temporal patterns (spikes, level shifts, frequency changes) that are more easily captured by first differences. A linear model on raw bytes and their first differences (127 features) should detect these local changes better than raw bytes alone, improving accuracy with minimal computational overhead (127*2 multiply-adds per item).
```

```python
"""label-diff-linear: linear model on raw bytes and first differences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4449464C  # "DIFL"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Build features: raw bytes (64) + first differences (63) = 127
    raw = X.astype(np.float64)
    diff = X[:, 1:].astype(np.float64) - X[:, :-1].astype(np.float64)
    feats = np.concatenate([raw, diff], axis=1)  # (n, 127)
    nfeat = feats.shape[1]

    # Standardize per feature on training data
    mu = feats.mean(axis=0)
    sigma = feats.std(axis=0)
    sigma[sigma == 0] = 1.0
    Z = (feats - mu) / sigma

    rng = np.random.default_rng(SEED)
    # Initialize weights for standardized features
    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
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
            probs = np.exp(scores)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # Gradients with L2
            grad_W = (z.T @ g).astype(np.float32) + L2 * W
            grad_b = g.sum(axis=0).astype(np.float32)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Absorb standardization into weights for raw features
    W_raw = (W / sigma).astype(np.float32)
    b_raw = (b - mu @ W_raw).astype(np.float32)

    # Write weights file: magic, nfeat, C, W_raw (nfeat*C floats), b_raw (C floats)
    out = struct.pack("<3i", MAGIC, nfeat, C)
    out += W_raw.astype("<f4").tobytes()
    out += b_raw.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 12 || hd[0] != 0x4449464C) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], C = hd[2];
    if (C != 2 || nfeat != 127) { fprintf(stderr, "unexpected model shape\n"); return 3; }
    long expected = 12 + (long)nfeat * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 3);
    const float *b = W + (long)nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Initialize scores with bias
        scores[0] = b[0]; scores[1] = b[1];

        // Raw bytes (features 0..63)
        for (int j = 0; j < 64; j++) {
            float val = (float)xi[j];
            scores[0] += val * W[j * 2 + 0];
            scores[1] += val * W[j * 2 + 1];
        }
        // First differences (features 64..126)
        for (int j = 0; j < 63; j++) {
            float diff = (float)(xi[j + 1] - xi[j]);
            int idx = 64 + j;
            scores[0] += diff * W[idx * 2 + 0];
            scores[1] += diff * W[idx * 2 + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```