```hypothesis
Family: label-cnn1d (tiny 1D CNN with 8 filters, kernel 5, global average pooling, linear head).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per-byte model cannot capture efficiently. A small CNN learns shift-invariant detectors for these patterns with very few parameters (~200) and low inference cost.
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5% (absolute), the added complexity is not justified.
```

```python
"""Tiny 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: Conv1d(8 filters, kernel=5, padding=2) -> ReLU -> GlobalAvgPool -> Linear(2).
Per-byte z-scoring stored in weights. Adam lr=1e-3, L2=1e-4, batch=64, epochs=100.
Weights format (little-endian):
  int32 magic=0x434E4E31, d=64, C=2, F=8, K=5
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 fc_w[F][C], fc_b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 100
F, K = 8, 5  # filters, kernel size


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-byte normalization statistics on full training set
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd).astype(np.float32)  # (n, d)

    rng = np.random.default_rng(SEED)
    # He initialization for conv (fan_in = K)
    scale = math.sqrt(2.0 / K)
    conv_w = (rng.normal(0, scale, (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    # Linear layer (fan_in = F)
    scale2 = math.sqrt(2.0 / F)
    fc_w = (rng.normal(0, scale2, (F, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):  # x: (B, d)
        # Conv1d with padding=2 -> (B, d, F)
        B = x.shape[0]
        pad = K // 2
        xp = np.pad(x, ((0, 0), (pad, pad)), mode='constant')  # (B, d+2*pad)
        # Simple loop over filters (F=8 small)
        h = np.zeros((B, d, F), np.float32)
        for f in range(F):
            w = conv_w[f]
            for i in range(d):
                h[:, i, f] = (xp[:, i:i+K] * w).sum(axis=1)
        h += conv_b
        h = np.maximum(h, 0)  # ReLU
        # Global average pooling -> (B, F)
        h = h.mean(axis=1)
        # Linear
        logits = h @ fc_w + fc_b
        return logits, h

    def softmax_grad(logits, y_idx):
        # logits (B, C), y_idx (B,)
        max_log = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - max_log)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)  # (B, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h = forward(xb)
            g = softmax_grad(logits, yb)  # (B, C)
            # Gradient wrt fc_w, fc_b
            grad_fc_w = h.T @ g + L2 * fc_w
            grad_fc_b = g.sum(axis=0)
            # Gradient wrt h
            gh = g @ fc_w.T  # (B, F)
            # Backprop through pooling (average)
            gh_pool = gh[:, None, :] / d  # (B, 1, F)
            # Backprop through ReLU
            # Need pre-activation values; recompute or store. Recompute for simplicity.
            B = xb.shape[0]
            pad = K // 2
            xp = np.pad(xb, ((0, 0), (pad, pad)), mode='constant')
            pre = np.zeros((B, d, F), np.float32)
            for f in range(F):
                w = conv_w[f]
                for i in range(d):
                    pre[:, i, f] = (xp[:, i:i+K] * w).sum(axis=1)
            pre += conv_b
            gh_relu = gh_pool * (pre > 0)  # (B, d, F)
            # Backprop through conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                grad_conv_b[f] = gh_relu[:, :, f].sum()
                for k in range(K):
                    grad_conv_w[f, k] = (gh_relu[:, :, f] * xp[:, k:k+d]).sum() + L2 * conv_w[f, k]
            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<5i", 0x434E4E31, d, C, F, K)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Tiny 1D CNN inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: see train.py. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *sd = mean + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *h = malloc(d * F * sizeof(float));  // pre-activation for conv
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int pad = K / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / sd[j];
        }
        // Conv1d with padding
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) sum += xn[idx] * w[kk];
                }
                h[t * F + f] = sum;
            }
        }
        // ReLU + Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) {
                float v = h[t * F + f];
                sum += (v > 0.0f) ? v : 0.0f;
            }
            pool[f] = sum / d;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```