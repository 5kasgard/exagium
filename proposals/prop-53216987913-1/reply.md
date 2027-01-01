```hypothesis
Family: label-conv1d — a tiny 1D CNN on per-position z-scored bytes.  
Why: the signal is a 64-sample noisy sinusoid; anomalies (spike, level shift, frequency change) are local temporal patterns that a linear per-position model cannot capture. A 1-layer conv (8 filters, kernel 5) + ReLU + global average pooling + linear head adds only ~200 params and ~5k MACs/item, well within budget.  
Failure signal: dev accuracy ≤ label-linear (≈90%) or instructions/item > 2× label-linear.
```
```python
"""label-conv1d: 1D CNN on z-scored time series for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score (lookup tables) -> Conv1d(1->F, K, padding=same) -> ReLU
-> GlobalAvgPool -> Linear(F->C). Exported as flat float32 arrays.
Magic 0x434E5631 ('CNV1'), then int32: d, F, K, C; then float32 arrays in order:
mean[d], inv_std[d], conv_w[F][K], conv_b[F], fc_w[C][F], fc_b[C]."""
import json, math, struct, sys

import numpy as np

F = 8          # number of filters
K = 5          # kernel size (odd)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def conv1d_forward(x, w, b):  # x: (N, d), w: (F, K), b: (F,) -> (N, d, F)
    N, d = x.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    out = np.zeros((N, d, F), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            out[:, :, f] += xp[:, k:k + d] * w[f, k]
        out[:, :, f] += b[f]
    return out


def conv1d_backward(grad_out, x, w):  # grad_out: (N, d, F), x: (N, d) -> grad_w (F,K), grad_b (F,), grad_x (N,d)
    N, d = x.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    grad_w = np.zeros_like(w, dtype=np.float32)
    grad_b = np.zeros_like(b, dtype=np.float32)
    grad_xp = np.zeros_like(xp, dtype=np.float32)
    for f in range(F):
        grad_b[f] = grad_out[:, :, f].sum()
        for k in range(K):
            grad_w[f, k] = (grad_out[:, :, f] * xp[:, k:k + d]).sum()
            grad_xp[:, k:k + d] += grad_out[:, :, f] * w[f, k]
    grad_x = grad_xp[:, pad:pad + d]
    return grad_w, grad_b, grad_x


def softmax_crossentropy_grad(logits, y):  # logits: (N,C), y: (N,) -> grad: (N,C)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2 and d == 64

    rng = np.random.default_rng(SEED)

    # per-position z-score statistics
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd
    X_norm = (X.astype(np.float32) - mu) * inv_sd  # (N, d)

    # init parameters
    w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)  # He init for ReLU
    b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (C, F))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [w, b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = X_norm.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]           # (B, d)
            yy = y[idx]               # (B,)

            # forward
            h = conv1d_forward(x, w, b)          # (B, d, F)
            h_relu = np.maximum(h, 0)
            pool = h_relu.mean(axis=1)           # (B, F)
            logits = pool @ fc_w.T + fc_b        # (B, C)

            # backward
            g_logits = softmax_crossentropy_grad(logits, yy)  # (B, C)
            g_pool = g_logits @ fc_w                # (B, F)
            g_fc_w = g_logits.T @ pool + L2 * fc_w  # (C, F)
            g_fc_b = g_logits.sum(axis=0)           # (C,)

            g_h_relu = g_pool[:, None, :] / d       # (B, 1, F) broadcast to (B, d, F)
            g_h = g_h_relu * (h > 0)                # (B, d, F)

            g_w, g_b, g_x = conv1d_backward(g_h, x, w)
            g_w += L2 * w

            grads = [g_w, g_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    out = struct.pack("<5i", 0x434E5631, d, F, K, C)
    out += mu.astype("<f4").tobytes()
    out += inv_sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (quantized sinusoid windows). Output: 1-byte class (0/1).
 * Weights format (little-endian):
 *   magic(0x434E5631), d, F, K, C (int32 each)
 *   mean[d], inv_std[d], conv_w[F][K], conv_b[F], fc_w[C][F], fc_b[C] (float32 each) */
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
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K % 2 == 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L*(2*d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float*)(hd + 5);
    const float *inv_std = mean + d;
    const float *conv_w = inv_std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = (float*)malloc(d * sizeof(float));
    float *conv_out = (float*)malloc(d * F * sizeof(float));
    float *pool = (float*)malloc(F * sizeof(float));
    float *logits = (float*)malloc(C * sizeof(float));

    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) * inv_std[j];
        }

        // conv1d + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + f * K;
            float bf = conv_b[f];
            for (int j = 0; j < d; j++) {
                float acc = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    acc += val * wf[kk];
                }
                conv_out[j * F + f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pool[f] = sum / d;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            const float *wfc = fc_w + c * F;
            for (int f = 0; f < F; f++) acc += pool[f] * wfc[f];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(pool); free(logits);
    if (x) free(x);
    return 0;
}
```