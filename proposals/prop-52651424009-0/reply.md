```hypothesis
Family: label-cnn1d (1D CNN for fixed-size byte sequences).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that per-byte linear models miss. A small 1D conv net with per-position z-scoring captures these efficiently.
Failure signal: Dev accuracy ≤ label-linear (≈0.90) or inference cost > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Per-position z-scoring, then Conv1d(16 filters, k=7, pad=3), ReLU, global max pool, Linear(16->2).
Deterministic (seed=1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
C_OUT, K, PAD = 16, 7, 3  # conv params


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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # per-position z-scoring
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd)  # (n, d)

    # init conv: (C_out, 1, K) -> we treat as (C_out, K) since in_ch=1
    W_conv = rng.normal(0, math.sqrt(2.0 / K), size=(C_OUT, K)).astype(np.float32)
    b_conv = np.zeros(C_OUT, np.float32)
    # init linear: (C_out, C)
    W_lin = rng.normal(0, math.sqrt(2.0 / C_OUT), size=(C_OUT, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    def forward(z):
        # z: (B, d)
        B = z.shape[0]
        # conv1d: (B, d) -> (B, C_out, d) with padding
        z_pad = np.pad(z, ((0, 0), (PAD, PAD)), mode='constant')  # (B, d+2*pad)
        out = np.zeros((B, C_OUT, d), np.float32)
        for i in range(d):
            patch = z_pad[:, i:i+K]  # (B, K)
            out[:, :, i] = patch @ W_conv.T + b_conv  # (B, C_out)
        h = np.maximum(out, 0)  # ReLU
        # global max pool over time
        pooled = h.max(axis=2)  # (B, C_out)
        logits = pooled @ W_lin + b_lin  # (B, C)
        return logits, h, pooled

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits, h, pooled = forward(z)
            g = softmax_grad(logits, yy)  # (B, C)

            # grad linear
            grad_W_lin = pooled.T @ g + L2 * W_lin
            grad_b_lin = g.sum(axis=0)

            # grad pooled
            g_pooled = g @ W_lin.T  # (B, C_out)

            # grad ReLU
            g_h = g_pooled[:, :, None] * (h > 0)  # (B, C_out, d)

            # grad conv
            z_pad = np.pad(z, ((0, 0), (PAD, PAD)), mode='constant')
            grad_W_conv = np.zeros_like(W_conv)
            for i in range(d):
                patch = z_pad[:, i:i+K]  # (B, K)
                grad_W_conv += g_h[:, :, i].T @ patch
            grad_W_conv += L2 * W_conv
            grad_b_conv = g_h.sum(axis=(0, 2))

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # export weights
    # magic, d, C_out, K, C
    header = struct.pack("<5i", 0x434E4E31, d, C_OUT, K, C)
    # mu[d], sd[d], W_conv[C_out*K], b_conv[C_out], W_lin[C_out*C], b_lin[C]
    blob = (mu.astype("<f4").tobytes() +
            sd.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + blob)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * 1D CNN: per-pos z-score -> Conv1d(16, k=7, pad=3) -> ReLU -> global max pool -> Linear(16->2) -> argmax */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C_out = hd[2], K = hd[3], C = hd[4];
    int PAD = K / 2;
    long expected = 20L + 4L * (2L * d + (long)C_out * K + C_out + (long)C_out * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    if (C < 1 || C > 256 || C_out < 1 || K < 1 || d != 64) { fprintf(stderr, "bad dims\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (long)C_out * K;
    const float *W_lin = b_conv + C_out;
    const float *b_lin = W_lin + (long)C_out * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *z = malloc(sizeof(float) * d);
    float *z_pad = malloc(sizeof(float) * (d + 2 * PAD));
    float *conv_out = malloc(sizeof(float) * C_out * d);
    float *pooled = malloc(sizeof(float) * C_out);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // per-position z-score
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) / sd[j];
        }

        // pad
        memset(z_pad, 0, sizeof(float) * (d + 2 * PAD));
        memcpy(z_pad + PAD, z, sizeof(float) * d);

        // conv1d
        for (int t = 0; t < d; t++) {
            for (int c = 0; c < C_out; c++) {
                float sum = b_conv[c];
                const float *w = W_conv + c * K;
                const float *p = z_pad + t;
                for (int kk = 0; kk < K; kk++) {
                    sum += p[kk] * w[kk];
                }
                conv_out[c * d + t] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // global max pool
        for (int c = 0; c < C_out; c++) {
            float mx = conv_out[c * d];
            for (int t = 1; t < d; t++) {
                float v = conv_out[c * d + t];
                if (v > mx) mx = v;
            }
            pooled[c] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int u = 0; u < C_out; u++) {
                sum += pooled[u] * W_lin[u * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(z); free(z_pad); free(conv_out); free(pooled); free(logits);
    return 0;
}
```