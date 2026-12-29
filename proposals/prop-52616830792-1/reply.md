```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 3, ReLU, global max‑pool, linear head) captures local temporal patterns (spikes, level shifts, frequency changes) that a per‑byte linear model misses. The model has ~100 parameters, trains in seconds, and adds only ~2k FLOPs/item over label-linear. Expected dev accuracy > label-linear by ≥0.5%. If dev accuracy does not beat label-linear, the hypothesis fails.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,1) -> Conv1d(8 filters, kernel=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(2).
Training: Adam lr=1e-3, batch=64, epochs=50, deterministic seed.
Weights layout (float32): magic=0x434E4E31, d=64, F=8, K=3, H=8, C=2,
mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[H][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 50
F = 8          # filters
K = 3          # kernel size
H = 8          # hidden (after pooling)
C = 2          # classes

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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # per-position normalization (ordinal)
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mean) / std   # (n, d)
    X = X[:, :, None]                               # (n, d, 1)

    rng = np.random.default_rng(SEED)
    # weights
    conv_w = (rng.uniform(-1, 1, (F, K, 1)) * math.sqrt(6.0 / (K * 1))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w   = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    fc_b   = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (b, d, 1)
        b = Xb.shape[0]
        # conv
        # im2col: (b, d, K) -> (b*d, K)
        col = np.zeros((b * d, K), np.float32)
        for i in range(K):
            idx = np.arange(d) + i - (K // 2)
            idx = np.clip(idx, 0, d - 1)
            col[:, i] = Xb[:, idx, 0].ravel()
        conv_out = col @ conv_w.reshape(K, F) + conv_b   # (b*d, F)
        conv_out = conv_out.reshape(b, d, F)
        relu = np.maximum(conv_out, 0)
        # global max pool
        pooled = relu.max(axis=1)                        # (b, F)
        # fc
        logits = pooled @ fc_w + fc_b                    # (b, C)
        return logits, pooled, relu, col

    def softmax_cross_entropy(logits, yb):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(yb)), yb] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(yb)), yb] -= 1.0
        grad /= len(yb)
        return loss, grad

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, pooled, relu, col = forward(Xb)
            loss, g_logits = softmax_cross_entropy(logits, yb)
            # fc grad
            g_fc_w = pooled.T @ g_logits
            g_fc_b = g_logits.sum(axis=0)
            g_pooled = g_logits @ fc_w.T
            # relu grad
            g_relu = g_pooled[:, None, :] * (relu > 0)   # (b, d, F)
            g_relu = g_relu.reshape(-1, F)
            # conv grad
            g_conv_w = col.T @ g_relu
            g_conv_b = g_relu.sum(axis=0)
            grads = [g_conv_w.reshape(F, K, 1), g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, F, K, H, C)
    blob = header
    blob += mean.astype("<f4").tobytes()
    blob += std.astype("<f4").tobytes()
    blob += conv_w.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += fc_w.astype("<f4").tobytes()
    blob += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN: 64 inputs -> conv1d(8 filters, kernel=3, pad=1) -> ReLU -> global max pool -> linear(2).
 * Weights layout (float32): magic=0x434E4E31, d=64, F=8, K=3, H=8, C=2,
 * mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[H][C], fc_b[C]. */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], H = hd[4], C = hd[5];
    if (d != 64 || F != 8 || K != 3 || H != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24
        + d * 2                       // mean, std
        + F * K                       // conv_w
        + F                           // conv_b
        + H * C                       // fc_w
        + C;                          // fc_b
    if (nw != 4 * expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_w   = p; p += H * C;
    const float *fc_b   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float x_norm[64];
    float conv_out[64][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // conv1d with padding=1
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - (K / 2);
                    if (idx >= 0 && idx < d) sum += x_norm[idx] * w[kk];
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f; // ReLU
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
            float sum = fc_b[c];
            for (int f = 0; f < H; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```