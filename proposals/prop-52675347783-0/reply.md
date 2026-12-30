```hypothesis
Family: tempfeat (temporal features + linear). Anomalies (spikes, level shifts, frequency changes) are local temporal patterns invisible to per-position independent models; first/second differences expose them with minimal compute. Failure: dev accuracy ≤ label-linear (shows temporal features don't help beyond per-position stats).
```

```python
"""tempfeat: temporal feature expansion (z-scored values + 1st/2nd differences) + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x54454D31, d, H=0, C; float32 mean[d], inv_std[d], W[feat_dim][C], b[C].
feat_dim = d + (d-1) + (d-2) = 3d-3 = 189 for d=64."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D31  # 'TEM1'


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
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position statistics on training data
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    inv_std = 1.0 / std

    # Compute features: z, diff1, diff2
    Z = (Xf - mean) * inv_std  # (n, d)
    diff1 = Z[:, 1:] - Z[:, :-1]           # (n, d-1)
    diff2 = diff1[:, 1:] - diff1[:, :-1]   # (n, d-2)
    feat = np.concatenate([Z, diff1, diff2], axis=1).astype(np.float32)  # (n, 3d-3)
    n, feat_dim = feat.shape

    # Logistic regression weights
    W = (rng.uniform(-1, 1, (feat_dim, C)) * math.sqrt(6.0 / feat_dim)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            f, yy = feat[idx], y[idx]
            logits = f @ W + b
            g = softmax_grad(logits, yy)
            grad_W = f.T @ g + L2 * W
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

    # Pack weights: magic, d, H=0, C, mean[d], inv_std[d], W[feat_dim][C], b[C]
    out = struct.pack("<4i", MAGIC, d, 0, C)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* tempfeat inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Features: z-scored values + 1st/2nd differences. Linear 2-class classifier.
 * Output: one byte per record (class index 0 or 1). */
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
    if (nw < 16 || hd[0] != 0x54454D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int feat_dim = 3 * d - 3;  // 189
    long expected = 16L + 4L * (2L * d + (long)feat_dim * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + d;
    const float *W = inv_std + d;
    const float *b = W + (long)feat_dim * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64], diff1[63], diff2[62];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-scored values
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) * inv_std[j];
        }
        // 1st differences
        for (int j = 0; j < d - 1; j++) {
            diff1[j] = z[j + 1] - z[j];
        }
        // 2nd differences
        for (int j = 0; j < d - 2; j++) {
            diff2[j] = diff1[j + 1] - diff1[j];
        }

        // Linear classifier: scores = features @ W + b
        scores[0] = b[0]; scores[1] = b[1];
        // z features (0..63)
        for (int j = 0; j < d; j++) {
            float v = z[j];
            scores[0] += v * W[(long)j * C + 0];
            scores[1] += v * W[(long)j * C + 1];
        }
        // diff1 features (64..126)
        for (int j = 0; j < d - 1; j++) {
            float v = diff1[j];
            int idx = d + j;
            scores[0] += v * W[(long)idx * C + 0];
            scores[1] += v * W[(long)idx * C + 1];
        }
        // diff2 features (127..188)
        for (int j = 0; j < d - 2; j++) {
            float v = diff2[j];
            int idx = d + (d - 1) + j;
            scores[0] += v * W[(long)idx * C + 0];
            scores[1] += v * W[(long)idx * C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```