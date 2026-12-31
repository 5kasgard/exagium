```hypothesis
Family: label-diff-linear. Linear model on raw bytes plus first and second differences (192 features) to capture spikes, level shifts, and frequency changes. Bakes feature standardization into weights for fast inference. Expects >0.98 accuracy on dev; if accuracy <= label-linear (0.9695), the feature set is insufficient.
```

```python
"""label-diff-linear: linear model on raw, diff1, diff2 features (192 dims).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4449464C  # 'DIFL'
N_FEAT = 192        # 64 raw + 64 diff1 + 64 diff2
N_CLASS = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8 -> (n, 192) float32
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    f[:, :64] = X.astype(np.float32)
    # diff1
    f[:, 64] = 0.0
    f[:, 65:128] = X[:, 1:].astype(np.float32) - X[:, :-1].astype(np.float32)
    # diff2
    f[:, 128:130] = 0.0
    f[:, 130:] = f[:, 66:128] - f[:, 65:127]
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    assert card["input"]["bytes"] == 64 and card["classes"] == 2

    rng = np.random.default_rng(SEED)
    Z = compute_features(X)  # (n, 192)

    # Standardize features
    mean = Z.mean(axis=0, dtype=np.float64)
    std = Z.std(axis=0, dtype=np.float64)
    std[std == 0] = 1.0
    Z = ((Z - mean) / std).astype(np.float32)

    # Initialize weights
    k = Z.shape[1]
    W = (rng.uniform(-1, 1, (k, N_CLASS)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(N_CLASS, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)  # (batch, C)
            # gradients
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Bake standardization into weights: W_scaled = W / std, b_scaled = b - mean @ W_scaled
    inv_std = (1.0 / std).astype(np.float32)
    W_scaled = (W.T * inv_std).T  # (k, C)
    b_scaled = b - (mean.astype(np.float32) @ W_scaled)

    # Write weights.bin
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASS)
    out += b_scaled.astype("<f4").tobytes()
    out += W_scaled.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-diff-linear infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x4449464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = (int)hd[1], n_class = (int)hd[2];
    if (n_feat != 192 || n_class != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L * n_class + 4L * (long)n_feat * n_class;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 3);
    const float *weight = bias + n_class;  // row-major: [feat][class]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features on the fly
        float feat[192];
        // raw
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // diff1
        feat[64] = 0.0f;
        for (int j = 1; j < 64; j++) feat[64 + j] = (float)xi[j] - (float)xi[j - 1];
        // diff2
        feat[128] = 0.0f; feat[129] = 0.0f;
        for (int j = 2; j < 64; j++) feat[130 + j - 2] = feat[64 + j] - feat[64 + j - 1];

        // scores = bias + feat @ weight
        scores[0] = bias[0]; scores[1] = bias[1];
        for (int f = 0; f < 192; f++) {
            float val = feat[f];
            scores[0] += val * weight[f * 2 + 0];
            scores[1] += val * weight[f * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```