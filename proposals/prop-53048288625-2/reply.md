```hypothesis
We propose a 1D CNN family (label-cnn1d) that captures local temporal patterns in the 64-sample sinusoid windows. The anomalies (spike, level shift, frequency change) manifest as local or global deviations; a small convolutional layer with global pooling can detect these efficiently. If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis fails.
```
```python
"""1D CNN family for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position normalization -> conv1d (8 filters, kernel 3, padding 1) -> ReLU
-> global average pooling -> dense (8->2). Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], W_conv[F*K], b_conv[F], W_dense[F*C], b_dense[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 3          # conv filters, kernel size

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
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # per-position normalization
    rng = np.random.default_rng(SEED)
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    X = ((X_bytes.astype(np.float32) - mean) / std)   # (n, d)

    # parameters
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_dense = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    b_dense = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # forward
            # conv1d with padding=1
            x_pad = np.pad(x, ((0,0),(1,1)), mode='constant')   # (B, d+2)
            z = np.zeros((B, F, d), np.float32)
            for f in range(F):
                for k in range(K):
                    z[:, f, :] += W_conv[f, k] * x_pad[:, k:k+d]
                z[:, f, :] += b_conv[f]
            h = np.maximum(z, 0)
            pool = h.mean(axis=2)                     # (B, F)
            logits = pool @ W_dense + b_dense         # (B, C)
            # softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # loss gradient
            d_logits = probs
            d_logits[np.arange(B), yy] -= 1.0
            d_logits /= B

            # backward dense
            d_W_dense = pool.T @ d_logits + L2 * W_dense
            d_b_dense = d_logits.sum(axis=0)
            d_pool = d_logits @ W_dense.T

            # backward pooling
            d_h = d_pool[:, :, None] / d

            # backward ReLU
            d_z = d_h * (z > 0)

            # backward conv
            d_W_conv = np.zeros_like(W_conv)
            d_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                d_b_conv[f] = d_z[:, f, :].sum()
                for k in range(K):
                    d_W_conv[f, k] = np.sum(d_z[:, f, :] * x_pad[:, k:k+d])
            d_W_conv += L2 * W_conv

            grads = [d_W_conv, d_b_conv, d_W_dense, d_b_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, K, C)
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
/* 1D CNN inference for anomaly detection: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + (long)d * 2 * 4 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *z = malloc(F * d * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding=1
        for (int f = 0; f < F; f++) {
            float *zf = z + f * d;
            for (int p = 0; p < d; p++) {
                float acc = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - 1;
                    if (idx >= 0 && idx < d) {
                        acc += W_conv[f * K + kk] * x_norm[idx];
                    }
                }
                zf[p] = acc > 0.0f ? acc : 0.0f;  // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            float *zf = z + f * d;
            for (int p = 0; p < d; p++) sum += zf[p];
            pool[f] = sum / d;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float acc = b_dense[c];
            for (int f = 0; f < F; f++) {
                acc += pool[f] * W_dense[f * C + c];
            }
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(z); free(pool); free(logits);
    free(wb); free(x);
    return 0;
}
```