```hypothesis
Family: label-conv1d – a tiny 1D CNN (8 filters, kernel 3, global max pooling, linear head) with per-position input normalization. Anomalies (spikes, level shifts, frequency changes) are local temporal patterns that convolutions detect better than per-position linear models. The model adds only ~1.5k FLOPs/item and ~2KB weights. If dev accuracy does not beat label-linear by ≥1%, the extra complexity is not justified.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x434E5631, d, F, K, C; float32 mean[d], std[d], conv_w[K][F], conv_b[F], dense_w[F][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 30
F, K, C = 8, 3, 2  # filters, kernel size, classes


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, std):
    return (X - mean) / std


def conv1d_forward(x, W, b):  # x: (N, d), W: (K, F), b: (F,) -> (N, F, d)
    N, d = x.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    out = np.zeros((N, F, d), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            out[:, f, :] += xp[:, k:k + d] * W[k, f]
        out[:, f, :] += b[f]
    return np.maximum(out, 0)  # ReLU


def global_max_pool(h):  # h: (N, F, d) -> (N, F)
    return h.max(axis=2)


def dense_forward(m, W, b):  # m: (N, F), W: (F, C), b: (C,) -> (N, C)
    return m @ W + b


def softmax_cross_entropy_grad(logits, y):  # logits: (N, C), y: (N,)
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # per-position normalization stats
    X_float = X_bytes.astype(np.float32)
    mean = X_float.mean(axis=0)
    std = X_float.std(axis=0)
    std[std == 0] = 1.0
    X = normalize(X_float, mean, std)

    rng = np.random.default_rng(SEED)
    # init weights
    W_conv = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_dense = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            h = conv1d_forward(xb, W_conv, b_conv)          # (B, F, d)
            m = global_max_pool(h)                           # (B, F)
            logits = dense_forward(m, W_dense, b_dense)      # (B, C)
            # backward
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)
            # dense grads
            g_W_dense = m.T @ g_logits + L2 * W_dense
            g_b_dense = g_logits.sum(axis=0)
            g_m = g_logits @ W_dense.T                       # (B, F)
            # max pool grad: route gradient to max positions
            g_h = np.zeros_like(h)
            for f in range(F):
                max_pos = h[:, f, :].argmax(axis=1)
                g_h[np.arange(len(yb)), f, max_pos] = g_m[:, f]
            # ReLU grad
            g_h[h <= 0] = 0
            # conv grads
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            pad = K // 2
            xb_pad = np.pad(xb, ((0, 0), (pad, pad)), mode='constant')
            for f in range(F):
                for k in range(K):
                    g_W_conv[k, f] = (xb_pad[:, k:k + d] * g_h[:, f, :]).sum(axis=0)
                g_b_conv[f] = g_h[:, f, :].sum(axis=0)
            g_W_conv += L2 * W_conv

            grads = [g_W_conv, g_b_conv, g_W_dense, g_b_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E5631  # "CNV1"
    out = struct.pack("<5I", magic, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434E5631, d, F, K, C; float32 mean[d], std[d],
 *   conv_w[K][F], conv_b[F], dense_w[F][C], dense_b[C]. */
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
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + (long)d * 2 * 4 + (long)K * F * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)K * F;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *h = malloc(sizeof(float) * F * d);
    float *m = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }
        // conv1d + ReLU
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    float val = (idx >= 0 && idx < d) ? xnorm[idx] : 0.0f;
                    sum += val * conv_w[kk * F + f];
                }
                h[f * d + t] = sum > 0 ? sum : 0;
            }
        }
        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = h[f * d];
            for (int t = 1; t < d; t++) {
                float v = h[f * d + t];
                if (v > mx) mx = v;
            }
            m[f] = mx;
        }
        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) {
                sum += m[f] * dense_w[f * C + c];
            }
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```