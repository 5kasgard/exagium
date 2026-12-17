```hypothesis
Family: label-conv1d – a tiny 1D CNN (kernel=3, 8 filters) with ReLU, global max-pooling, and a linear head.
Why: anomalies are local (spikes, edges) or global (level/frequency shifts); a conv layer captures translation-invariant temporal patterns that a linear model misses, while max-pooling aggregates evidence across the 64-sample window. Only ~100 parameters keep inference fast.
Failure signal: dev accuracy does not exceed label-linear by ≥0.5% (absolute) at similar or lower CPU cost.
```

```python
"""label-conv1d: 1D CNN (kernel=3, 8 filters) + ReLU + global max-pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
K = 8          # number of filters
KERNEL = 3     # convolution kernel size
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 1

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
    assert d == 64 and C == 2 and KERNEL == 3

    rng = np.random.default_rng(SEED)

    # Per-position normalization (ordinal z-score)
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mean) / std   # (N, d)

    n = X.shape[0]

    # Initialize weights
    # conv: (K, KERNEL)
    scale = math.sqrt(6.0 / KERNEL)
    conv_w = (rng.uniform(-1, 1, (K, KERNEL)) * scale).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    # fc: (K, C)
    scale2 = math.sqrt(6.0 / K)
    fc_w = (rng.uniform(-1, 1, (K, C)) * scale2).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Pre-pad indices for convolution (padding=1)
    # We'll implement im2col manually for speed
    def forward(X_batch):
        B = X_batch.shape[0]
        # pad with zeros on both sides
        X_pad = np.pad(X_batch, ((0,0),(1,1)), mode='constant')  # (B, d+2)
        # Convolution: for each filter, each position
        pre = np.empty((B, d, K), np.float32)
        for k in range(K):
            w = conv_w[k]
            # vectorized over positions
            for i in range(d):
                pre[:, i, k] = (X_pad[:, i:i+KERNEL] * w).sum(axis=1) + conv_b[k]
        act = np.maximum(pre, 0)
        # Global max pooling over time
        pool_max = act.max(axis=1)          # (B, K)
        pool_argmax = act.argmax(axis=1)    # (B, K)
        logits = pool_max @ fc_w + fc_b     # (B, C)
        return pre, act, pool_max, pool_argmax, logits

    def backward(pre, act, pool_argmax, logits, y_batch):
        B = len(y_batch)
        # Softmax gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        dlogits = probs / B

        # fc gradients
        dfc_w = pool_max.T @ dlogits + L2 * fc_w
        dfc_b = dlogits.sum(axis=0)

        # pool_max gradients
        dpool = dlogits @ fc_w.T   # (B, K)

        # Max-pooling backward: only max positions get gradient
        dact = np.zeros_like(act)
        for k in range(K):
            dact[np.arange(B), pool_argmax[:, k], k] = dpool[:, k]

        # ReLU backward
        dpre = dact * (pre > 0)

        # Convolution backward
        dconv_w = np.zeros_like(conv_w)
        dconv_b = np.zeros_like(conv_b)
        X_pad = np.pad(X_batch, ((0,0),(1,1)), mode='constant')
        for k in range(K):
            for j in range(KERNEL):
                dconv_w[k, j] = (X_pad[:, j:j+d] * dpre[:, :, k]).sum() + L2 * conv_w[k, j]
            dconv_b[k] = dpre[:, :, k].sum()

        return [dconv_w, dconv_b, dfc_w, dfc_b]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            pre, act, pool_max, pool_argmax, logits = forward(X_batch)
            grads = backward(pre, act, pool_argmax, logits, y_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, KERNEL, C; then mean, std, conv_w, conv_b, fc_w, fc_b
    magic = 0x434E5631  # "CNV1"
    header = struct.pack("<5i", magic, d, K, KERNEL, C)
    body = (mean.tobytes() + std.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D conv (kernel=3, K filters) + ReLU + global max-pool + linear.
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], KERNEL = hd[3], C = hd[4];
    if (d != 64 || KERNEL != 3 || K != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected size: header(20) + mean[64]*4 + std[64]*4 + conv_w[8*3]*4 + conv_b[8]*4 + fc_w[8*2]*4 + fc_b[2]*4
    long expected = 20 + (long)(d*2 + K*KERNEL + K + K*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)K * KERNEL;
    const float *fc_w = conv_b + K;
    const float *fc_b = fc_w + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float max_val[8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        // Convolution + ReLU + global max-pool
        for (int f = 0; f < K; f++) max_val[f] = -1e30f;
        for (int p = 0; p < d; p++) {
            for (int f = 0; f < K; f++) {
                float sum = conv_b[f];
                for (int jj = 0; jj < KERNEL; jj++) {
                    int idx = p + jj - 1; // padding=1
                    if (idx >= 0 && idx < d) sum += norm[idx] * conv_w[(long)f * KERNEL + jj];
                }
                float val = sum > 0.0f ? sum : 0.0f;
                if (val > max_val[f]) max_val[f] = val;
            }
        }

        // Linear layer
        float score0 = fc_b[0], score1 = fc_b[1];
        for (int f = 0; f < K; f++) {
            score0 += max_val[f] * fc_w[(long)f * C + 0];
            score1 += max_val[f] * fc_w[(long)f * C + 1];
        }
        unsigned char best = (score1 > score0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```