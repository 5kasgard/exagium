```hypothesis
The anomaly patterns (spike, level shift, frequency change) are local or global temporal structures that a linear model on per-position z-scored values cannot capture well. A tiny 1D CNN with 8 filters of kernel size 3 and global max pooling can detect these patterns with only 178 float32 parameters and ~1500 multiply-adds per item. If dev accuracy does not exceed label-linear by at least 1%, the family is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(1->8, kernel=3, ReLU) -> GlobalMaxPool -> Linear(8->2).
Weights: magic 0x434E4E31, d, num_filters, kernel_size, C; then mean[d], std[d], conv_w[8*3], conv_b[8], fc_w[8*2], fc_b[2] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, BETA1, BETA2, EPS = 1e-3, 0.9, 0.999, 1e-8
BATCH = 64
EPOCHS = 50
NUM_FILTERS = 8
KERNEL_SIZE = 3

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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position normalization on full training set
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std

    n = X_norm.shape[0]
    # model parameters
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(x_batch):
        # x_batch: (B, d)
        B = x_batch.shape[0]
        # conv1d: (B, d - KERNEL_SIZE + 1, NUM_FILTERS)
        conv_out = np.zeros((B, d - KERNEL_SIZE + 1, NUM_FILTERS), np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, :, f] += x_batch[:, k:k + conv_out.shape[1]] * conv_w[f, k]
        conv_out += conv_b
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pool over time
        pool_out = conv_out.max(axis=1)  # (B, NUM_FILTERS)
        # linear
        scores = pool_out @ fc_w + fc_b  # (B, C)
        return scores, pool_out, conv_out

    def loss_grad(scores, y_batch):
        # softmax cross-entropy gradient
        B = scores.shape[0]
        scores_max = scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B  # (B, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]
            scores, pool_out, conv_out = forward_batch(x_batch)
            grad_scores = loss_grad(scores, y_batch)  # (B, C)

            # gradients
            grad_fc_w = pool_out.T @ grad_scores  # (NUM_FILTERS, C)
            grad_fc_b = grad_scores.sum(axis=0)   # (C,)
            grad_pool = grad_scores @ fc_w.T      # (B, NUM_FILTERS)

            # max pool gradient: only the max position gets gradient
            grad_conv = np.zeros_like(conv_out)
            for b in range(grad_pool.shape[0]):
                for f in range(NUM_FILTERS):
                    max_pos = np.argmax(conv_out[b, :, f])
                    grad_conv[b, max_pos, f] = grad_pool[b, f]

            # ReLU gradient already applied by zeroing where conv_out <= 0 (but conv_out is post-ReLU, so we need pre-ReLU mask)
            # We need pre-ReLU activations. We'll recompute or store. For simplicity, we stored conv_out after ReLU.
            # We can store pre-ReLU in forward, but to save memory we recompute pre-ReLU sign from conv_out > 0.
            # Actually conv_out is post-ReLU, so pre-ReLU > 0 exactly where conv_out > 0.
            grad_conv[conv_out == 0] = 0

            # conv gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_conv_w[f, k] = np.sum(x_batch[:, k:k + grad_conv.shape[1]] * grad_conv[:, :, f])
                grad_conv_b[f] = grad_conv[:, :, f].sum()

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # write weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        float x_norm[64];
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mean[j]) / std[j];

        // conv1d + ReLU
        int L = d - K + 1;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < L; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) sum += x_norm[t + kk] * conv_w[f * K + kk];
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < L; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_w[f * C + c];
            scores[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```