```hypothesis
Family: label-cnn1d (1D CNN with global max pooling).  
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in 64-sample sinusoids. A small 1D convolution (kernel=3, 8 filters) + ReLU + global max pooling captures shift-invariant features better than a linear model, while staying tiny (≈700 B weights) and fast (≈2 µs/item).  
Failure signal: If dev accuracy ≤ label-linear (≈0.90) or instructions/item > 2× label-linear, the family is not worthwhile.
```

```python
"""label-cnn1d: 1D CNN (8 filters, kernel=3) + global max pool + dense for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only. Weight format:
  magic=0x434E4E31, d=64, F=8, K=3, C=2
  float32: mean[d], std[d], W[F][K], b_conv[F], W_dense[F][C], b_dense[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
F, K = 8, 3          # filters, kernel size
C = 2                # classes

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

    # per-position z-score normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd           # (n, d)

    # weights
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_dense = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xb):
        # xb: (B, d)
        # conv1d: (B, d-K+1, F)
        B = xb.shape[0]
        L = d - K + 1
        conv_out = np.zeros((B, L, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += xb[:, k:k+L] * W_conv[f, k]
        conv_out += b_conv
        np.maximum(conv_out, 0, out=conv_out)       # ReLU
        # global max pool over time
        pooled = conv_out.max(axis=1)               # (B, F)
        # dense
        logits = pooled @ W_dense + b_dense         # (B, C)
        return logits, pooled, conv_out

    def loss_grad(logits, yy):
        # softmax + cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return probs / len(yy)                      # (B, C)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, conv_out = forward(xb)
            g_logits = loss_grad(logits, yb)        # (B, C)

            # dense gradients
            g_W_dense = pooled.T @ g_logits + L2 * W_dense
            g_b_dense = g_logits.sum(axis=0)

            # backprop through max pool
            g_pooled = g_logits @ W_dense.T         # (B, F)
            g_conv = np.zeros_like(conv_out)
            # max pool gradient routing
            for f in range(F):
                max_idx = conv_out[:, :, f].argmax(axis=1)
                for b in range(len(yb)):
                    g_conv[b, max_idx[b], f] = g_pooled[b, f]

            # conv gradients
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = g_conv.sum(axis=(0, 1))
            for f in range(F):
                for k in range(K):
                    g_W_conv[f, k] = (xb[:, k:k+L] * g_conv[:, :, f]).sum() + L2 * W_conv[f, k]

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
    magic = 0x434E4E31  # "CNN1"
    blob = struct.pack("<5i", magic, d, F, K, C)
    blob += mu.astype("<f4").tobytes()
    blob += sd.astype("<f4").tobytes()
    blob += W_conv.astype("<f4").tobytes()
    blob += b_conv.astype("<f4").tobytes()
    blob += W_dense.astype("<f4").tobytes()
    blob += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20
        + d*4 + d*4          // mean, std
        + F*K*4              // W_conv
        + F*4                // b_conv
        + F*C*4              // W_dense
        + C*4;               // b_dense
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *W_conv = p; p += F*K;
    const float *b_conv = p; p += F;
    const float *W_dense = p; p += F*C;
    const float *b_dense = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float conv_out[62][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv1d + ReLU
        int L = d - K + 1; // 62
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < L; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++)
                    sum += xn[t+kk] * W_conv[f*K + kk];
                conv_out[t][f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[0][f];
            for (int t = 1; t < L; t++)
                if (conv_out[t][f] > m) m = conv_out[t][f];
            pooled[f] = m;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++)
                sum += pooled[f] * W_dense[f*C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```