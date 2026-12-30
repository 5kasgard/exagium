```hypothesis
Family: label-conv1d — a 1-layer 1D CNN (16 filters, kernel 5, global max-pool, linear head) on per-position z-scored bytes.
Why: anomalies (spikes, level shifts, frequency changes) create local temporal patterns that convolutions detect better than position-wise linear models, while global max-pooling gives translation invariance for spike/shift location.
Failure: if dev accuracy ≤ label-linear or inference cost >2× label-linear.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
F = 16          # number of filters
K = 5           # kernel size
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
PAD = K // 2    # padding to keep length 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Per-position normalization on full training set
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0) + 1e-8
    Xn = (Xf - mean) / std  # (n, d)
    # Initialize parameters
    rng = np.random.default_rng(SEED)
    # He init for conv (fan_in = K)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Xavier for fc (fan_in = F)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    # Pre-allocate buffers for batch
    X_pad = np.zeros((BATCH, d + 2*PAD), np.float32)
    conv_out = np.zeros((BATCH, F, d), np.float32)
    h = np.zeros((BATCH, F, d), np.float32)
    pool = np.zeros((BATCH, F), np.float32)
    logits = np.zeros((BATCH, C), np.float32)
    probs = np.zeros((BATCH, C), np.float32)
    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            b = len(idx)
            xb = Xn[idx]  # (b, d)
            yb = y[idx]
            # Pad
            X_pad[:b, PAD:PAD+d] = xb
            # Forward conv
            conv_out[:b] = conv_b[None, :, None]  # (b, F, d)
            for f in range(F):
                for k in range(K):
                    conv_out[:b, f, :] += X_pad[:b, k:k+d] * conv_w[f, k]
            # ReLU
            np.maximum(conv_out[:b], 0, out=h[:b])
            # Global max pool
            pool[:b] = h[:b].max(axis=2)
            # FC
            logits[:b] = pool[:b] @ fc_w + fc_b
            # Softmax + cross-entropy grad
            max_log = logits[:b].max(axis=1, keepdims=True)
            exp_log = np.exp(logits[:b] - max_log)
            probs[:b] = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(b), yb] -= 1.0
            dlogits = probs[:b] / b
            # Backward fc
            dfc_w = pool[:b].T @ dlogits + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpool = dlogits @ fc_w.T  # (b, F)
            # Backward pool (max)
            dh = np.zeros((b, F, d), np.float32)
            for i in range(b):
                for f in range(F):
                    max_pos = np.argmax(h[i, f])
                    dh[i, f, max_pos] = dpool[i, f]
            # Backward conv
            dconv_w = np.zeros((F, K), np.float32)
            dconv_b = np.zeros(F, np.float32)
            for f in range(F):
                dconv_b[f] = dh[:b, f, :].sum()
                for k in range(K):
                    dconv_w[f, k] = (dh[:b, f, :] * X_pad[:b, k:k+d]).sum() + L2 * conv_w[f, k]
            dconv_b += L2 * conv_b
            # Adam update
            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Save weights
    # Magic: 'CONV' = 0x434F4E56
    out = struct.pack("<5i", 0x434F4E56, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D CNN: per-position z-score, 16 filters kernel 5, ReLU, global max pool, linear to 2 classes. */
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
    if (nw < 20) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) {
        fprintf(stderr, "bad weights: unexpected dims %d %d %d %d\n", d, F, K, C); return 3;
    }
    long expected = 20L + (long)d * 8 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    float *mean = (float *)(hd + 5);
    float *std = mean + d;
    float *conv_w = std + d;
    float *conv_b = conv_w + (long)F * K;
    float *fc_w = conv_b + F;
    float *fc_b = fc_w + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc((long)F * d * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    int PAD = K / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        for (int f = 0; f < F; f++) {
            float bias = conv_b[f];
            for (int p = 0; p < d; p++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int pos = p + kk - PAD;
                    if (pos >= 0 && pos < d) {
                        sum += x_norm[pos] * conv_w[f * K + kk];
                    }
                }
                conv_out[f * d + p] = sum > 0.0f ? sum : 0.0f;
            }
        }
        for (int f = 0; f < F; f++) {
            float maxv = -INFINITY;
            for (int p = 0; p < d; p++) {
                float v = conv_out[f * d + p];
                if (v > maxv) maxv = v;
            }
            pool[f] = maxv;
        }
        for (int c = 0; c < C; c++) logits[c] = fc_b[c];
        for (int f = 0; f < F; f++) {
            for (int c = 0; c < C; c++) {
                logits[c] += pool[f] * fc_w[f * C + c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```