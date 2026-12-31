```hypothesis
The anomaly types (spike, level shift, frequency change) create distinctive local patterns in the 64-sample windows. A tiny 1D CNN with 8 filters of kernel size 3, followed by global max pooling and a linear layer, can detect these patterns with very few operations. Per-position z-score normalization handles the sinusoid's varying amplitude. This model should exceed label-linear's 0.9695 accuracy while staying under 10k instructions/item. Failure would be if accuracy is ≤0.9695 or instructions exceed 20k.
```

```python
"""Tiny 1D CNN for anomaly detection: per-position z-score, 8 filters of size 3, ReLU, global max pooling, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

F, K, SEED = 8, 3, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 30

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
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # per-position z-score tables
    mean = X.mean(axis=0).astype(np.float32)
    std  = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    table = ((np.arange(256, dtype=np.float32)[:, None] - mean) / std).T  # (d, 256)

    # normalize training data
    Xn = table[np.arange(d), X.T].T  # (n, d)

    # He init for ReLU
    conv_W = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    lin_W  = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    lin_b  = np.zeros(C, np.float32)

    params = [conv_W, conv_b, lin_W, lin_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, d)
        B = Xb.shape[0]
        # conv valid: (B, d-K+1, F)
        conv_out = np.zeros((B, d - K + 1, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += Xb[:, k:k + d - K + 1] * conv_W[f, k]
            conv_out[:, :, f] += conv_b[f]
        relu = np.maximum(conv_out, 0)
        pool = relu.max(axis=1)  # (B, F)
        logits = pool @ lin_W + lin_b  # (B, C)
        return conv_out, relu, pool, logits

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # (B, C)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = Xn[idx], y[idx]
            conv_out, relu, pool, logits = forward(Xb)
            g_logits = loss_grad(logits, yb)  # (B, C)

            # linear grads
            g_lin_W = pool.T @ g_logits + L2 * lin_W
            g_lin_b = g_logits.sum(axis=0)

            # pool grad (max pooling: route gradient to max positions)
            g_pool = g_logits @ lin_W.T  # (B, F)
            g_relu = np.zeros_like(relu)
            for b in range(B):
                for f in range(F):
                    max_pos = np.argmax(relu[b, :, f])
                    g_relu[b, max_pos, f] = g_pool[b, f]

            # ReLU grad
            g_conv = g_relu * (conv_out > 0)

            # conv grads
            g_conv_W = np.zeros_like(conv_W)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    g_conv_W[f, k] = np.sum(Xb[:, k:k + d - K + 1] * g_conv[:, :, f]) + L2 * conv_W[f, k]
                g_conv_b[f] = g_conv[:, :, f].sum()

            grads = [g_conv_W, g_conv_b, g_lin_W, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, F, K, C; table[d][256]; conv_W[F][K]; conv_b[F]; lin_W[F][C]; lin_b[C]
    magic = 0x434E4E31  # "CNN1"
    hdr = struct.pack("<5i", magic, d, F, K, C)
    body = table.astype("<f4").tobytes()
    body += conv_W.astype("<f4").tobytes()
    body += conv_b.astype("<f4").tobytes()
    body += lin_W.astype("<f4").tobytes()
    body += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```

```c
/* Tiny 1D CNN inference: ./infer weights.bin in.rec N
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (d * 256 + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *table = (const float *)(hd + 5);
    const float *conv_W = table + d * 256;
    const float *conv_b = conv_W + F * K;
    const float *lin_W  = conv_b + F;
    const float *lin_b  = lin_W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pool[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize on the fly
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = table[j * 256 + xi[j]];

        // conv + ReLU + global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t <= d - K; t++) {
                float sum = conv_b[f];
                sum += xn[t]     * conv_W[f * K + 0];
                sum += xn[t + 1] * conv_W[f * K + 1];
                sum += xn[t + 2] * conv_W[f * K + 2];
                if (sum > 0 && sum > maxv) maxv = sum;
            }
            pool[f] = (maxv == -1e30f) ? 0.0f : maxv;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float s = lin_b[c];
            for (int f = 0; f < F; f++) s += pool[f] * lin_W[f * C + c];
            scores[c] = s;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```