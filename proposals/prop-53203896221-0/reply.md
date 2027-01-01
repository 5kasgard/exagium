```hypothesis
Family: label-tcn1 (tiny 1D CNN). Why: anomalies are local (spikes), sustained (level shifts), or spectral (frequency changes) perturbations of a noisy sinusoid; a width-3 convolution with 8 filters and global max-pooling can detect these temporal patterns better than per-sample linear weights. Failure sign: dev accuracy ≤ label-linear (≈0.95) or instructions/item ≥ 2× label-linear.
```
```python
"""label-tcn1: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1d(8 filters, kernel=3, valid) → ReLU → GlobalMaxPool → Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Weights format (little-endian): magic(0x54434E31), d, H, C, K; float32 mean[d], std[d], conv_W[H][K], conv_b[H], dense_W[H][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

H = 8          # number of filters
K = 3          # kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    assert d == 64 and C == 2 and K == 3

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, d)

    # init weights
    conv_W = (rng.uniform(-1, 1, (H, K)) * math.sqrt(6.0 / K)).astype(np.float32)  # (H, K)
    conv_b = np.zeros(H, np.float32)
    dense_W = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)  # (H, C)
    dense_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, dense_W, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                       # (B, d)
            yy = y[idx]                       # (B,)

            # forward
            # conv valid: (B, d-K+1, H)
            B = x.shape[0]
            L = d - K + 1
            conv_out = np.zeros((B, L, H), np.float32)
            for h in range(H):
                for k in range(K):
                    conv_out[:, :, h] += x[:, k:k+L] * conv_W[h, k]
                conv_out[:, :, h] += conv_b[h]
            h_relu = np.maximum(conv_out, 0)                  # (B, L, H)
            pool = h_relu.max(axis=1)                         # (B, H)
            logits = pool @ dense_W + dense_b                 # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)      # (B, C)

            # backward dense
            grad_dense_W = pool.T @ grad_logits               # (H, C)
            grad_dense_b = grad_logits.sum(axis=0)            # (C,)
            grad_pool = grad_logits @ dense_W.T               # (B, H)

            # backward pool (max)
            grad_h_relu = np.zeros_like(h_relu)
            for b in range(B):
                for h in range(H):
                    pos = np.argmax(h_relu[b, :, h])
                    grad_h_relu[b, pos, h] = grad_pool[b, h]

            # backward ReLU
            grad_conv_out = grad_h_relu * (conv_out > 0)

            # backward conv
            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = np.zeros_like(conv_b)
            for h in range(H):
                grad_conv_b[h] = grad_conv_out[:, :, h].sum()
                for k in range(K):
                    grad_conv_W[h, k] = (x[:, k:k+L] * grad_conv_out[:, :, h]).sum()

            # L2 regularization
            grad_conv_W += L2 * conv_W
            grad_dense_W += L2 * dense_W

            grads = [grad_conv_W, grad_conv_b, grad_dense_W, grad_dense_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, H, C, K)
    body = (mu.tobytes() + sd.tobytes() +
            conv_W.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            dense_W.astype("<f4").tobytes() + dense_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Input record: d=64 bytes. Output: one byte class (0/1).
 * Weights: magic(0x54434E31), d, H, C, K; float32 mean[d], std[d], conv_W[H][K], conv_b[H], dense_W[H][C], dense_b[C]. */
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
    if (d != 64 || H != 8 || C != 2 || K != 3) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)H * K + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *conv_W = p; p += (long)H * K;
    const float *conv_b = p; p += H;
    const float *dense_W = p; p += (long)H * C;
    const float *dense_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * H);
    float *pool = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv valid
        int L = d - K + 1;
        for (int h = 0; h < H; h++) {
            float b = conv_b[h];
            for (int l = 0; l < L; l++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++)
                    acc += xn[l + kk] * conv_W[h * K + kk];
                conv_out[l * H + h] = acc > 0 ? acc : 0;  // ReLU fused
            }
        }

        // global max pool
        for (int h = 0; h < H; h++) {
            float m = conv_out[h];  // l=0
            for (int l = 1; l < L; l++) {
                float v = conv_out[l * H + h];
                if (v > m) m = v;
            }
            pool[h] = m;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float acc = dense_b[c];
            for (int h = 0; h < H; h++)
                acc += pool[h] * dense_W[h * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```