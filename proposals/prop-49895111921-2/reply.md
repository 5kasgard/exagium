```hypothesis
Family: label-cnn1d – a tiny 1D CNN with 16 filters (kernel=3), ReLU, global max-pool, and a linear head.
Why: anomalies are local (spike, level shift, frequency change); a length-3 convolution can detect these patterns better than a linear model over raw bytes.
Failure signal: if dev accuracy does not exceed label-linear, the anomalies are either not local or the linear per-position z-scoring already captures them.
```

```python
"""label-cnn1d: 1D CNN (16 filters, kernel=3) + global max-pool + linear head for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x434E4E31, d=64, F=16, K=3, C=2
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 fc_w[F][C], fc_b[C]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
F = 16          # number of filters
K = 3           # kernel size
PAD = 1         # padding to keep length 64
C = 2           # classes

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

    # per-position z-scoring (ordinal types)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd)  # (n, d)

    # Model parameters (float32)
    rng = np.random.default_rng(SEED)
    # He init for ReLU conv
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # conv1d with padding=1
        # manual implementation for clarity and speed on small sizes
        xp = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')  # (B, d+2)
        # sliding windows
        h = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                h[:, :, f] += xp[:, k:k+d] * conv_w[f, k]
            h[:, :, f] += conv_b[f]
        h = np.maximum(h, 0)  # ReLU
        # global max pool over time
        pooled = h.max(axis=1)  # (B, F)
        # linear
        logits = pooled @ fc_w + fc_b  # (B, C)
        return logits, h, pooled

    def softmax_cross_entropy_grad(logits, y):
        # logits (B, C), y (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B  # (B, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h, pooled = forward(xb)
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # gradients
            # fc
            g_fc_w = pooled.T @ g_logits + L2 * fc_w  # (F, C)
            g_fc_b = g_logits.sum(axis=0)             # (C,)
            # pooled
            g_pooled = g_logits @ fc_w.T              # (B, F)
            # max-pool: gradient routed to max positions
            g_h = np.zeros_like(h)
            # for each sample and filter, find max position(s)
            max_pos = np.argmax(h, axis=1)  # (B, F)
            for b in range(xb.shape[0]):
                for f in range(F):
                    g_h[b, max_pos[b, f], f] = g_pooled[b, f]
            # ReLU
            g_h[h <= 0] = 0
            # conv
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            xp = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')
            for f in range(F):
                for k in range(K):
                    g_conv_w[f, k] = np.sum(xp[:, k:k+d] * g_h[:, :, f]) + L2 * conv_w[f, k]
                g_conv_b[f] = np.sum(g_h[:, :, f])
            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    conv_w, conv_b, fc_w, fc_b = params
    magic = 0x434E4E31
    expected = (16 + 4*d*2 + 4*F*K + 4*F + 4*F*C + 4*C)
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    assert len(out) == expected, f"size mismatch {len(out)} != {expected}"
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d=64, F=16, K=3, C=2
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20L + 4L*d*2 + 4L*F*K + 4L*F + 4L*F*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = (const float *)(std + d);
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w   = conv_b + F;
    const float *fc_b   = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *h = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding=1 (K=3)
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1; // padding=1
                    if (idx >= 0 && idx < d) acc += xn[idx] * conv_w[f * K + kk];
                }
                h[j * F + f] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = h[j * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) {
                acc += pooled[f] * fc_w[f * C + c];
            }
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```