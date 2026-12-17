```hypothesis
Family: label-cnn1d — a tiny 1D CNN (8 filters, kernel 3, ReLU, global max-pool, linear head).
Why: anomalies are local temporal patterns (spike, level shift, frequency change) that a shift-invariant
convolution can detect with far fewer parameters than a per-position linear model. The global max-pool
aggregates the strongest response anywhere in the 64-sample window, giving translation invariance.
Failure signal: if dev accuracy ≤ label-linear (≈90% on this task) or inference cost exceeds 2× label-linear.
```

```python
"""label-cnn1d: tiny 1D CNN for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score (64 mean/std) -> Conv1D(8 filters, kernel=3, ReLU)
-> GlobalMaxPool -> Linear(2). Trained with Adam on full train set (4000 samples).
Exported weights.bin: magic 0x434E4E31, d=64, C=2, K=3, F=8; then float32 arrays:
mean[64], std[64], conv_w[8][3], conv_b[8], fc_w[8][2], fc_b[2] (all little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
K, F, C = 3, 8, 2  # kernel, filters, classes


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
    assert d == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # per-position z-score on full train set
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X - mean) / std).astype(np.float32)  # (n, 64)

    # init weights
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(z):  # z: (batch, 64)
        # conv1d: (batch, 62, F)
        batch = z.shape[0]
        out = np.zeros((batch, 64 - K + 1, F), np.float32)
        for f in range(F):
            for k in range(K):
                out[:, :, f] += z[:, k:k + 64 - K + 1] * conv_w[f, k]
            out[:, :, f] += conv_b[f]
        np.maximum(out, 0, out=out)  # ReLU
        # global max pool over time -> (batch, F)
        pooled = out.max(axis=1)
        # linear
        logits = pooled @ fc_w + fc_b
        return logits, pooled, out

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Xn[idx], y[idx]
            logits, pooled, conv_out = forward(z)
            g_logits = softmax_grad(logits, yy)  # (batch, C)
            # fc grads
            g_fc_w = pooled.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            # backprop through pool: only max positions get gradient
            g_pooled = g_logits @ fc_w.T  # (batch, F)
            g_conv_out = np.zeros_like(conv_out)
            for f in range(F):
                max_idx = conv_out[:, :, f].argmax(axis=1)
                g_conv_out[np.arange(len(yy)), max_idx, f] = g_pooled[:, f]
            # ReLU grad
            g_conv_out *= (conv_out > 0)
            # conv grads
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                g_conv_b[f] = g_conv_out[:, :, f].sum()
                for k in range(K):
                    g_conv_w[f, k] = (z[:, k:k + 64 - K + 1] * g_conv_out[:, :, f]).sum()
            g_conv_w += L2 * conv_w
            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # "CNN1"
    out = struct.pack("<5i", magic, d, C, K, F)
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
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d=64, C=2, K=3, F=8
 *   float32 mean[64], std[64], conv_w[8][3], conv_b[8], fc_w[8][2], fc_b[2] */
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
    int d = hd[1], C = hd[2], K = hd[3], F = hd[4];
    if (d != 64 || C != 2 || K != 3 || F != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t exp = 20 + 4L * (64 + 64 + F * K + F + F * C + C);
    if (nw != (long)exp) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += 64;
    const float *std  = p; p += 64;
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += F * C;
    const float *fc_b = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float zn[64], conv_out[62][8], pooled[8], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) zn[j] = (xi[j] - mean[j]) / std[j];
        // conv1d + ReLU
        for (int t = 0; t < 62; t++) {
            for (int f = 0; f < F; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) acc += zn[t + kk] * conv_w[f * K + kk];
                conv_out[t][f] = acc > 0 ? acc : 0;
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[0][f];
            for (int t = 1; t < 62; t++) if (conv_out[t][f] > mx) mx = conv_out[t][f];
            pooled[f] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * fc_w[f * C + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```