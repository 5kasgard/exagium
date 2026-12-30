```hypothesis
Family: anocnn (tiny 1D CNN with per-position normalization, 4 filters of size 3, global average pooling, linear classifier).
Why: Anomalies are local patterns (spike, level shift, frequency change) that a small CNN can detect with weight sharing across the 64 time steps. Per-position z-scoring handles the non-stationary sinusoid baseline. The model has only 154 parameters, so inference is a few hundred operations per item and training is fast.
Failure: If dev accuracy ≤ 0.98 or instructions per item > 5000, the hypothesis is wrong.
```

```python
"""anocnn: tiny 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  int32 magic=0xA1B2C3D4, d, C, F, K
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 fc_w[F][C], fc_b[C]
"""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
F = 4          # number of filters
K = 3          # kernel size
MAGIC = 0xA1B2C3D4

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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (n, d)

    # initialize parameters
    # conv: (F, K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / (K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # fc: (F, C)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def conv1d(x, w, b):
        # x: (B, d), w: (F, K), b: (F,) -> (B, d, F)
        B = x.shape[0]
        out = np.zeros((B, d, F), np.float32)
        pad = K // 2
        for f in range(F):
            for k in range(K):
                idx = np.arange(-pad + k, d - pad + k)
                # zero padding
                valid = (idx >= 0) & (idx < d)
                x_pad = np.zeros((B, d), np.float32)
                x_pad[:, valid] = x[:, idx[valid]]
                out[:, :, f] += x_pad * w[f, k]
            out[:, :, f] += b[f]
        return out

    def forward(x):
        # x: (B, d)
        h = conv1d(x, conv_w, conv_b)          # (B, d, F)
        h = np.maximum(h, 0)                    # ReLU
        h = h.mean(axis=1)                      # (B, F) global avg pool
        logits = h @ fc_w + fc_b                # (B, C)
        return logits, h

    def loss_grad(logits, y):
        # softmax cross-entropy gradient wrt logits
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B   # (B, C)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx]
            yb = y[idx]
            B = len(yb)

            # forward
            h_conv = conv1d(xb, conv_w, conv_b)   # (B, d, F)
            h_relu = np.maximum(h_conv, 0)
            h_pool = h_relu.mean(axis=1)           # (B, F)
            logits = h_pool @ fc_w + fc_b          # (B, C)

            # loss gradient
            g_logits = loss_grad(logits, yb)       # (B, C)

            # backward fc
            g_fc_w = h_pool.T @ g_logits + L2 * fc_w   # (F, C)
            g_fc_b = g_logits.sum(axis=0)              # (C,)

            # backward pool (average over d)
            g_pool = g_logits @ fc_w.T / d             # (B, F)

            # backward ReLU
            g_relu = g_pool[:, None, :] * (h_conv > 0)   # (B, d, F)

            # backward conv
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            pad = K // 2
            for f in range(F):
                for k in range(K):
                    idx_k = np.arange(-pad + k, d - pad + k)
                    valid = (idx_k >= 0) & (idx_k < d)
                    x_pad = np.zeros((B, d), np.float32)
                    x_pad[:, valid] = xb[:, idx_k[valid]]
                    g_conv_w[f, k] = (x_pad * g_relu[:, :, f]).sum() + L2 * conv_w[f, k]
                g_conv_b[f] = g_relu[:, :, f].sum()

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<5i", MAGIC, d, C, F, K))
        f.write(mean.astype("<f4").tobytes())
        f.write(std.astype("<f4").tobytes())
        f.write(conv_w.astype("<f4").tobytes())
        f.write(conv_b.astype("<f4").tobytes())
        f.write(fc_w.astype("<f4").tobytes())
        f.write(fc_b.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* anocnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0xA1B2C3D4, d, C, F, K
 *   float32 mean[d], std[d]
 *   float32 conv_w[F][K], conv_b[F]
 *   float32 fc_w[F][C], fc_b[C]
 */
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
    if (nw < 20 || hd[0] != 0xA1B2C3D4) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 4 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2L*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *fc_w = ptr; ptr += F * C;
    const float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_norm[64];
    float conv_out[64][4];
    float pool[4];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            in_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution with padding=1 (zero)
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j - 1 + kk; // padding=1
                    if (idx >= 0 && idx < d) sum += in_norm[idx] * conv_w[f * K + kk];
                }
                conv_out[j][f] = sum;
            }
        }

        // ReLU + global average pooling
        for (int f = 0; f < F; f++) {
            float s = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j][f];
                if (v > 0.0f) s += v;
            }
            pool[f] = s / d;
        }

        // fully connected
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```