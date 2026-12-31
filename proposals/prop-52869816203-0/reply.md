```hypothesis
Family: label-tcn1 (tiny 1D CNN). Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small convolutional layer can detect better than per-byte logistic regression. The model uses 8 filters of kernel 5 with ReLU, global average pooling, and a linear head. If dev accuracy does not exceed label-linear, the anomalies are not locally distinguishable or the model capacity is insufficient.
```
```python
"""label-tcn1: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-position z-score -> Conv1d(8 filters, kernel=5, padding=2) -> ReLU -> GlobalAvgPool -> Linear(2).
Exported weights: magic 0x54434E31, d, F, K, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
FILTERS = 8
KERNEL = 5
PADDING = 2
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30
CLIP_GRAD = 1.0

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
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # model parameters
    conv_w = (rng.normal(0, math.sqrt(2.0 / (KERNEL * 1)), (FILTERS, KERNEL)).astype(np.float32))
    conv_b = np.zeros(FILTERS, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C)).astype(np.float32))
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward_batch(xb):  # xb: (b, d)
        b = xb.shape[0]
        # conv1d with padding
        xp = np.pad(xb, ((0,0), (PADDING, PADDING)), mode='constant')  # (b, d+2*pad)
        # im2col
        cols = np.lib.stride_tricks.sliding_window_view(xp, KERNEL, axis=1)  # (b, d, K)
        # conv: (b, d, K) @ (F, K)^T -> (b, d, F)
        conv_out = np.einsum('bdk,fk->bdf', cols, conv_w) + conv_b  # (b, d, F)
        relu_out = np.maximum(conv_out, 0)
        # global average pool over d
        pooled = relu_out.mean(axis=1)  # (b, F)
        logits = pooled @ lin_w + lin_b  # (b, C)
        return logits, pooled, relu_out, cols

    def loss_grad(logits, yb):
        # softmax cross entropy
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        grad_logits = probs / len(yb)
        return grad_logits.astype(np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, relu_out, cols = forward_batch(xb)
            g_logits = loss_grad(logits, yb)

            # gradients
            g_lin_w = pooled.T @ g_logits + L2 * lin_w
            g_lin_b = g_logits.sum(axis=0)
            g_pooled = g_logits @ lin_w.T  # (b, F)
            g_relu = g_pooled[:, None, :] / d  # (b, 1, F)
            g_relu = np.broadcast_to(g_relu, relu_out.shape) * (relu_out > 0)
            g_conv_b = g_relu.sum(axis=(0,1))
            g_conv_w = np.einsum('bdk,bdf->fk', cols, g_relu) + L2 * conv_w
            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # export
    magic = 0x54434E31
    header = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: one byte class (0 or 1).
 * Weights format: magic 0x54434E31, int32 d, F, K, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]. */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || d != 64 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d + ReLU, accumulate for global average pooling
        memset(pooled, 0, F * sizeof(float));
        int pad = (K - 1) / 2;
        for (int p = 0; p < d; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - pad;
                    float val = (idx >= 0 && idx < d) ? norm[idx] : 0.0f;
                    sum += val * conv_w[(long)f * K + kk];
                }
                if (sum > 0.0f) pooled[f] += sum;
            }
        }
        for (int f = 0; f < F; f++) pooled[f] /= d;

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[(long)f * C + c];
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(norm); free(pooled); free(logits);
    return 0;
}
```