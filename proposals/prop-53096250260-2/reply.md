```hypothesis
Family: label-tcn (tiny 1D temporal convolution, kernel=3, 8 channels, global average pool, linear head).
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; weight-sharing conv captures them better than per-position linear model with ~100x fewer parameters and similar inference cost.
Failure signal: Dev accuracy ≤ label-linear baseline, or CPU cost per item >2× label-linear.
```
```python
"""label-tcn: Tiny 1D temporal convolution for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(k=3, C=8, shared) -> ReLU -> GlobalAvgPool -> Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1, deterministic.
Weights: magic=0x54434E31, d, H, C, k; float32 mean[d], std[d], Wconv[k*H], bconv[H], Wfc[H*C], bfc[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K, H, C = 3, 8, 2  # kernel, channels, classes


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
    assert d == 64 and card["classes"] == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # Parameters
    Wconv = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
    bconv = np.zeros(H, np.float32)
    Wfc = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    bfc = np.zeros(C, np.float32)
    params = [Wconv, bconv, Wfc, bfc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)
            b = x.shape[0]

            # Forward
            # Conv: (b, d-K+1, H)
            conv_out = np.zeros((b, d - K + 1, H), np.float32)
            for k in range(K):
                conv_out += x[:, k:k + d - K + 1, None] * Wconv[k, :]
            conv_out += bconv
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)  # (b, H)
            logits = pool_out @ Wfc + bfc     # (b, C)

            # Softmax + cross-entropy gradient
            maxlog = logits.max(axis=1, keepdims=True)
            exp = np.exp(logits - maxlog)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # Backward
            grad_Wfc = pool_out.T @ grad_logits + L2 * Wfc
            grad_bfc = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ Wfc.T  # (b, H)
            grad_relu = grad_pool[:, None, :] / (d - K + 1) * (relu_out > 0)  # (b, d-K+1, H)
            grad_bconv = grad_relu.sum(axis=(0, 1))
            grad_Wconv = np.zeros((K, H), np.float32)
            for k in range(K):
                grad_Wconv[k] = (x[:, k:k + d - K + 1].transpose(1, 0, 2) @ grad_relu).sum(axis=0) + L2 * Wconv[k]
            # No need to backprop to input

            grads = [grad_Wconv, grad_bconv, grad_Wfc, grad_bfc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, H, C, K
    header = struct.pack("<5i", 0x54434E31, d, H, C, K)
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    body += Wconv.astype("<f4").tobytes() + bconv.astype("<f4").tobytes()
    body += Wfc.astype("<f4").tobytes() + bfc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-tcn inference: ./infer weights.bin in.rec N
 * 1D conv(k=3, H=8) -> ReLU -> GlobalAvgPool -> Linear(2) -> argmax.
 * Weights: magic 0x54434E31, d, H, C, K; float32 mean[d], std[d], Wconv[K*H], bconv[H], Wfc[H*C], bfc[C]. */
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
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || H != 8 || C != 2 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + K * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *Wconv = std + d;
    const float *bconv = Wconv + K * H;
    const float *Wfc   = bconv + H;
    const float *bfc   = Wfc + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv = malloc(sizeof(float) * (d - K + 1) * H);
    float *pool = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv + ReLU
        int out_len = d - K + 1;
        for (int t = 0; t < out_len; t++) {
            for (int c = 0; c < H; c++) {
                float acc = bconv[c];
                for (int kk = 0; kk < K; kk++) acc += xn[t + kk] * Wconv[kk * H + c];
                conv[t * H + c] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // Global average pool
        for (int c = 0; c < H; c++) {
            float sum = 0.0f;
            for (int t = 0; t < out_len; t++) sum += conv[t * H + c];
            pool[c] = sum / out_len;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = bfc[c];
            for (int h = 0; h < H; h++) acc += pool[h] * Wfc[h * C + c];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```