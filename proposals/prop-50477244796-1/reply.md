```hypothesis
Family: label-conv1d – a tiny 1D CNN (kernel=5, 8 channels, global average pooling, linear head).  
Why: Anomalies are local (spikes) or spectral (frequency changes); a small convolutional layer can learn shift-invariant detectors for such patterns, while per-position linear models cannot. The model has ~200 parameters, so inference stays fast.  
Failure signal: If dev accuracy ≤ label-linear, the anomalies are not captured by local filters or the model is too small.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(1,8,k=5,padding=same) -> ReLU -> GlobalAvgPool -> Linear(8,2).
Deterministic (seed 1), Adam, single thread."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, no tuning split used)
SEED = 1
KERNEL = 5
OUT_CH = 8
LR = 1e-3
WD = 1e-4
BATCH = 64
EPOCHS = 50
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x434E4E31  # 'CNN1' little-endian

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

    # Per-position normalization (z-score)
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu.astype(np.float32)) / sd.astype(np.float32)  # (n,64)

    # Parameters
    # Conv: weight (OUT_CH, 1, KERNEL), bias (OUT_CH,)
    # FC: weight (C, OUT_CH), bias (C,)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL), (OUT_CH, KERNEL)).astype(np.float32)
    b_conv = np.zeros(OUT_CH, np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / OUT_CH), (C, OUT_CH)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    # Adam state
    params = [W_conv, b_conv, W_fc, b_fc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Padding for same convolution
    pad = KERNEL // 2
    Xp = np.pad(Xn, ((0,0), (pad, pad)), mode='constant')  # (n, 64+2*pad)

    def forward_batch(xb):  # xb: (B, 64)
        B = xb.shape[0]
        xbp = np.pad(xb, ((0,0), (pad, pad)), mode='constant')  # (B, 64+2*pad)
        # Conv: (B, OUT_CH, 64)
        conv_out = np.zeros((B, OUT_CH, 64), np.float32)
        for c in range(OUT_CH):
            w = W_conv[c]  # (KERNEL,)
            # vectorized over batch and output positions
            for k in range(KERNEL):
                conv_out[:, c, :] += w[k] * xbp[:, k:k+64]
            conv_out[:, c, :] += b_conv[c]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global average pool -> (B, OUT_CH)
        pool = conv_out.mean(axis=2)
        # FC
        logits = pool @ W_fc.T + b_fc  # (B, C)
        return logits, pool, conv_out

    def loss_and_grad(logits, yb):
        B = logits.shape[0]
        # Softmax + cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - logits_max)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
        # Gradient of loss w.r.t logits
        grad_logits = probs.copy()
        grad_logits[np.arange(B), yb] -= 1.0
        grad_logits /= B
        return loss, grad_logits

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xn[idx]
            yb = y[idx]
            logits, pool, conv_out = forward_batch(xb)
            loss, g_logits = loss_and_grad(logits, yb)

            # Backprop
            B = xb.shape[0]
            # FC gradients
            g_W_fc = g_logits.T @ pool + WD * W_fc
            g_b_fc = g_logits.sum(axis=0)
            g_pool = g_logits @ W_fc  # (B, OUT_CH)

            # Pooling gradient (global average)
            g_conv_out = g_pool[:, :, None] / 64.0  # (B, OUT_CH, 1) broadcast to (B, OUT_CH, 64)

            # ReLU gradient
            g_conv_out[conv_out == 0] = 0.0

            # Conv gradients
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            # Input gradient not needed (no further layers)
            for c in range(OUT_CH):
                g_b_conv[c] = g_conv_out[:, c, :].sum()
                for k in range(KERNEL):
                    # xbp[:, k:k+64] is (B, 64)
                    g_W_conv[c, k] = (g_conv_out[:, c, :] * xbp[idx, k:k+64]).sum()
                g_W_conv[c] += WD * W_conv[c]

            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Export weights
    # Format: magic, d, KERNEL, OUT_CH, C
    # then mu[64], sd[64] (float32)
    # then W_conv[OUT_CH, KERNEL], b_conv[OUT_CH]
    # then W_fc[C, OUT_CH], b_fc[C]
    header = struct.pack("<5i", MAGIC, d, KERNEL, OUT_CH, C)
    body = (mu.astype(np.float32).tobytes() +
            sd.astype(np.float32).tobytes() +
            W_conv.astype(np.float32).tobytes() +
            b_conv.astype(np.float32).tobytes() +
            W_fc.astype(np.float32).tobytes() +
            b_fc.astype(np.float32).tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    int d = hd[1], KERNEL = hd[2], OUT_CH = hd[3], C = hd[4];
    if (d != 64 || C != 2 || KERNEL != 5 || OUT_CH != 8) { fprintf(stderr, "unsupported architecture\n"); return 3; }
    int pad = KERNEL / 2;
    long expected = 20 + (long)(d + d + OUT_CH * KERNEL + OUT_CH + C * OUT_CH + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mu = ptr; ptr += d;
    const float *sd = ptr; ptr += d;
    const float *W_conv = ptr; ptr += OUT_CH * KERNEL;
    const float *b_conv = ptr; ptr += OUT_CH;
    const float *W_fc = ptr; ptr += C * OUT_CH;
    const float *b_fc = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xp = malloc((d + 2 * pad) * sizeof(float));
    float *conv_out = malloc(OUT_CH * d * sizeof(float));
    float *pool = malloc(OUT_CH * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and pad
        for (int j = 0; j < d; j++) {
            xp[pad + j] = (xi[j] - mu[j]) / sd[j];
        }
        for (int j = 0; j < pad; j++) {
            xp[j] = 0.0f;
            xp[pad + d + j] = 0.0f;
        }

        // Conv1D + ReLU
        for (int c = 0; c < OUT_CH; c++) {
            const float *wc = W_conv + c * KERNEL;
            float bc = b_conv[c];
            for (int t = 0; t < d; t++) {
                float sum = bc;
                for (int kk = 0; kk < KERNEL; kk++) {
                    sum += wc[kk] * xp[t + kk];
                }
                conv_out[c * d + t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int c = 0; c < OUT_CH; c++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[c * d + t];
            pool[c] = sum / d;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int u = 0; u < OUT_CH; u++) sum += pool[u] * W_fc[c * OUT_CH + u];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```