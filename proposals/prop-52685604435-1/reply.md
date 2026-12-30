```hypothesis
Family: label-temporal (linear on raw + first/second differences). Anomalies in sinusoids (spikes, level shifts, frequency changes) manifest as large local derivatives. A linear model on [x, Δx, Δ²x] (189 features) captures these without non-linearities. Expect >5% accuracy gain over label-linear (which uses only x). If dev accuracy ≤ label-linear, low-order differences don't separate the anomalies.
```
```python
"""label-temporal: linear classifier on raw + first/second differences for 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per window: 64 raw (z-scored per position), 63 first diffs, 62 second diffs → 189 features.
Logistic regression with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Weights format: magic 0x54454D50, n_feat, n_classes; float32 mean[n_feat], std[n_feat], W[n_feat, n_classes], b[n_classes]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D50  # 'TEMP'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    C = card["classes"]
    assert d == 64

    # Build features: raw, diff1, diff2
    X = X_bytes.astype(np.float32)
    diff1 = X[:, 1:] - X[:, :-1]           # (n, 63)
    diff2 = diff1[:, 1:] - diff1[:, :-1]   # (n, 62)
    Z = np.concatenate([X, diff1, diff2], axis=1).astype(np.float32)  # (n, 189)
    n_feat = Z.shape[1]

    # Z-score per feature
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    # Train logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (n_feat, C)) * math.sqrt(6.0 / n_feat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    out = struct.pack("<3i", MAGIC, n_feat, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-temporal infer: ./infer weights.bin in.rec N
 * Features: raw[64], diff1[63], diff2[62] → 189 features, z-scored, linear + softmax argmax.
 * Weights format: magic 0x54454D50, n_feat, n_classes; float32 mean[n_feat], std[n_feat], W[n_feat*n_classes], b[n_classes]. */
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
    uint8_t *wbuf = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x54454D50) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (C < 1 || C > 256 || n_feat != 189) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 12 + 4L * n_feat * 2 + 4L * n_feat * C + 4L * C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std = mean + n_feat;
    const float *W = std + n_feat;
    const float *b = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // raw features 0..63
        for (int j = 0; j < 64; j++) feat[j] = (xi[j] - mean[j]) / std[j];
        // diff1 features 64..126
        for (int j = 0; j < 63; j++) {
            float d = xi[j+1] - xi[j];
            feat[64 + j] = (d - mean[64 + j]) / std[64 + j];
        }
        // diff2 features 127..188
        for (int j = 0; j < 62; j++) {
            float d2 = (xi[j+2] - xi[j+1]) - (xi[j+1] - xi[j]);
            feat[127 + j] = (d2 - mean[127 + j]) / std[127 + j];
        }

        // logits = feat @ W + b
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < n_feat; f++) sum += feat[f] * W[(long)f * C + c];
            logits[c] = sum;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```