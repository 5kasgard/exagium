```hypothesis
Family: label-conv1d — a tiny 1D CNN (4 filters, kernel 5, ReLU, global max-pool, linear) with per-position input normalization.
Why: Anomalies are local (spikes) or spectral (frequency shifts) in 64-step sinusoids; a narrow convolutional layer can detect these patterns better than a position-wise linear model while staying extremely small (≈1 KB weights) and fast (≈2k FLOPs/item).
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5 pp, the anomalies are not locally separable or the linear model already captures them.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: per-position z-score → 1D conv (4 filters, kernel 5, stride 1, padding 2) → ReLU → global max-pool → linear (2 classes).
Exported weights: magic, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-5, 64, 80
F, K, C = 4, 5, 2  # filters, kernel, classes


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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # init weights
    W_conv = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # conv: (B, d, F)
        conv_out = np.zeros((B, d, F), np.float32)
        pad = K // 2
        x_pad = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += x_pad[:, k:k+d] * W_conv[f, k]
            conv_out[:, :, f] += b_conv[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pool over time
        pooled = conv_out.max(axis=1)  # (B, F)
        # linear
        logits = pooled @ W_lin + b_lin  # (B, C)
        return logits, pooled, conv_out

    def backward(x, y, logits, pooled, conv_out):
        B = x.shape[0]
        # softmax + cross-entropy grad
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        probs /= B  # (B, C)

        # linear grads
        grad_W_lin = pooled.T @ probs + L2 * W_lin  # (F, C)
        grad_b_lin = probs.sum(axis=0)              # (C,)

        # pool grad (max-pool)
        grad_pooled = probs @ W_lin.T  # (B, F)
        grad_conv = np.zeros_like(conv_out)
        # max-pool backward: route gradient to max positions
        for f in range(F):
            max_idx = conv_out[:, :, f].argmax(axis=1)
            grad_conv[np.arange(B), max_idx, f] = grad_pooled[:, f]
        # ReLU backward
        grad_conv[conv_out == 0] = 0

        # conv grads
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        pad = K // 2
        x_pad = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
        for f in range(F):
            for k in range(K):
                grad_W_conv[f, k] = (x_pad[:, k:k+d] * grad_conv[:, :, f]).sum() + L2 * W_conv[f, k]
            grad_b_conv[f] = grad_conv[:, :, f].sum()

        return [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, conv_out = forward(xb)
            grads = backward(xb, yb, logits, pooled, conv_out)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic 0x434F4E56 ("CONV"), d, F, K, C
    out = struct.pack("<5i", 0x434F4E56, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: 1 byte class (0/1).
 * Weights format: magic, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C].
 * No dynamic allocation per item; single-thread, libc+libm only. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 4 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L*(d + d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + F*K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float xn[64];
    float conv_out[64][4];
    float pooled[4];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv + ReLU
        int pad = K/2;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float acc = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - pad + kk;
                    if (idx >= 0 && idx < d) acc += xn[idx] * W_conv[f*K + kk];
                }
                conv_out[t][f] = acc > 0 ? acc : 0;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[0][f];
            for (int t = 1; t < d; t++) if (conv_out[t][f] > m) m = conv_out[t][f];
            pooled[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * W_lin[f*C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```