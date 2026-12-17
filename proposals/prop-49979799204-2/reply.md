```hypothesis
Family: label-conv1d. A 1D convolution (8 filters, kernel 3) with per-position z-scoring, ReLU, global max-pooling, and a linear head. Local temporal patterns (spikes, frequency shifts) are captured better than a linear model on raw bytes. Inference cost: ~1.5k multiply-adds/item. If dev accuracy does not exceed label-linear by ≥0.5%, the hypothesis fails.
```
```python
"""label-conv1d: 1D conv (8 filters, kernel 3) + ReLU + global max-pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
H, K = 8, 3          # 8 filters, kernel size 3
MAGIC = 0x434F4E31   # 'CON1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position z-scoring on training set
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd   # (n, d)

    rng = np.random.default_rng(SEED)
    # He init for conv (fan_in = K)
    scale = math.sqrt(2.0 / K)
    conv_w = rng.normal(0, scale, (H, K)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    # linear init (fan_in = H)
    scale2 = math.sqrt(2.0 / H)
    lin_w = rng.normal(0, scale2, (H, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)

            # forward: conv -> ReLU -> max-pool -> linear
            b = x.shape[0]
            # conv output: (b, H, d-K+1)
            conv_out = np.zeros((b, H, d - K + 1), np.float32)
            for h in range(H):
                for i in range(K):
                    conv_out[:, h, :] += x[:, i:i+d-K+1] * conv_w[h, i]
            conv_out += conv_b.reshape(1, H, 1)
            relu = np.maximum(conv_out, 0)
            pool = relu.max(axis=2)                     # (b, H)
            logits = pool @ lin_w + lin_b               # (b, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b                     # (b, C)

            # backprop
            grad_lin_w = pool.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T           # (b, H)

            grad_relu = grad_pool[:, :, None] * (relu > 0)  # (b, H, d-K+1)
            grad_conv_b = grad_relu.sum(axis=(0, 2))
            grad_conv_w = np.zeros_like(conv_w)
            for h in range(H):
                for i in range(K):
                    grad_conv_w[h, i] = (x[:, i:i+d-K+1] * grad_relu[:, h, :]).sum() + L2 * conv_w[h, i]

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # header: magic, d, H, C, K
    header = struct.pack("<5i", MAGIC, d, H, C, K)
    # mu[d], sd[d], conv_w[H*K], conv_b[H], lin_w[H*C], lin_b[C]
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.tobytes() + conv_b.tobytes() +
            lin_w.tobytes() + lin_b.tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (64). Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   int32 magic(0x434F4E31), d, H, C, K
 *   float32 mu[d], sd[d], conv_w[H*K], conv_b[H], lin_w[H*C], lin_b[C] */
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
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || C != 2 || K != 3 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (2L*d + (long)H*K + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (long)H * K;
    const float *lin_w = conv_b + H;
    const float *lin_b = lin_w + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inorm = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * sizeof(float));
    float *pool = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++)
            inorm[j] = (xi[j] - mu[j]) / sd[j];

        // conv + ReLU, track max per filter
        for (int h = 0; h < H; h++) pool[h] = -1e30f;
        for (int t = 0; t <= d - K; t++) {
            for (int h = 0; h < H; h++) {
                float sum = conv_b[h];
                for (int kk = 0; kk < K; kk++)
                    sum += inorm[t + kk] * conv_w[(long)h * K + kk];
                if (sum > pool[h]) pool[h] = sum;
            }
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int h = 0; h < H; h++)
                sum += pool[h] * lin_w[(long)h * C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```