```hypothesis
Family: label-conv1d – a tiny 1D CNN (8 filters, kernel 5, ReLU, global max-pool, linear) that exploits the temporal order of the 64 samples. Anomalies (spikes, level shifts, frequency changes) create local or global patterns that convolutions capture better than per-position linear weights. If dev accuracy does not exceed label-linear by ≥0.5 pp, the extra complexity is not justified.
```

```python
"""label-conv1d: 1D CNN for 64-sample ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score → Conv1d(1→8, k=5, pad=2) → ReLU → GlobalMaxPool → Linear(8→2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=30.
Weights format (little-endian):
  uint32 magic=0x434F4E56 ('CONV')
  int32  d=64, F=8, K=5, C=2
  float32 mean[64], std[64]
  float32 conv_w[8*5], conv_b[8]
  float32 fc_w[8*2], fc_b[2]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 30
F, K, C = 8, 5, 2  # filters, kernel, classes
PAD = K // 2
D = 64  # fixed by task

rng = np.random.default_rng(SEED)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kernel, pad):  # x: (B, D) -> (B, D, K)
    B, D = x.shape
    col = np.zeros((B, D, kernel), dtype=np.float32)
    for i in range(D):
        for k in range(kernel):
            idx = i + k - pad
            if 0 <= idx < D:
                col[:, i, k] = x[:, idx]
    return col  # (B, D, K)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, D)

    # init parameters
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, D)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # forward
            col = im2col(x, K, PAD)                 # (B, D, K)
            conv = np.einsum('bdk,fk->bfd', col, conv_w) + conv_b[None, None, :]  # (B, F, D)
            relu = np.maximum(conv, 0)
            pool = relu.max(axis=2)                 # (B, F)
            logits = pool @ fc_w + fc_b             # (B, C)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            grad = probs.copy()
            grad[np.arange(B), yy] -= 1.0
            grad /= B

            # backward
            g_fc_w = pool.T @ grad                  # (F, C)
            g_fc_b = grad.sum(axis=0)               # (C,)
            g_pool = grad @ fc_w.T                  # (B, F)
            g_relu = g_pool[:, :, None] * (relu > 0)  # (B, F, D)
            g_conv_w = np.einsum('bfd,bdk->fk', g_relu, col)  # (F, K)
            g_conv_b = g_relu.sum(axis=(0, 2))      # (F,)

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]

            # Adam update with L2 on weights (not biases)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                if i in (0, 2):  # conv_w, fc_w
                    gr += L2 * p
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, D, F, K, C)
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = (int)hd[1], F = (int)hd[2], K = (int)hd[3], C = (int)hd[4];
    if (D != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;
    size_t expected = 20 + 4 * (2 * D + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + D;
    const float *conv_w = sd + D;
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(D * sizeof(float));
    float *col = malloc(D * K * sizeof(float));
    float *conv_out = malloc(F * D * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // normalize
        for (int j = 0; j < D; j++)
            norm[j] = (xi[j] - mu[j]) / sd[j];

        // im2col
        for (int j = 0; j < D; j++) {
            for (int kk = 0; kk < K; kk++) {
                int idx = j + kk - PAD;
                col[j * K + kk] = (idx >= 0 && idx < D) ? norm[idx] : 0.0f;
            }
        }

        // conv + bias
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int j = 0; j < D; j++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++)
                    sum += col[j * K + kk] * w[kk];
                conv_out[f * D + j] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f * D];
            for (int j = 1; j < D; j++) {
                float v = conv_out[f * D + j];
                if (v > m) m = v;
            }
            pool[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++)
                sum += pool[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```