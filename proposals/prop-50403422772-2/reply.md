```hypothesis
Family: label-cnn1d — a tiny 1D CNN (16 filters, kernel 3, global max-pool, linear head).  
Why: anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear model on raw bytes cannot capture well. A small convolution learns shift-invariant detectors; max-pooling summarizes presence; the whole model has ~100 parameters, so inference is fast.  
Failure: dev accuracy ≤ label-linear, or instructions/item ≥ label-linear.
```

```python
"""label-cnn1d: 1D CNN for 64-byte time-series anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(16 filters, kernel=3, bias) -> ReLU -> GlobalMaxPool -> Linear(2) -> Softmax.
Trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=50).
Weights format (little-endian):
  magic(0x434E4E31), d=64, F=16, K=3, C=2
  mean[d], std[d] (float32)
  conv_w[F][K], conv_b[F] (float32)
  fc_w[F][C], fc_b[C] (float32)
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 50
F, K, C = 16, 3, 2  # filters, kernel size, classes
MAGIC = 0x434E4E31  # 'CNN1'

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

    # per-position z-score
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # init weights
    conv_w = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (batch, d)
        batch = x.shape[0]
        # conv1d: valid, stride 1 -> (batch, d-K+1, F)
        out = np.zeros((batch, d - K + 1, F), np.float32)
        for f in range(F):
            for k in range(K):
                out[:, :, f] += x[:, k:k + d - K + 1] * conv_w[f, k]
            out[:, :, f] += conv_b[f]
        # ReLU
        np.maximum(out, 0, out=out)
        # global max pool over time -> (batch, F)
        h = out.max(axis=1)
        # linear
        logits = h @ fc_w + fc_b
        return logits, h

    def softmax_cross_entropy_grad(logits, y_idx):
        # logits: (batch, C)
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)  # (batch, C)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h = forward(xb)
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (batch, C)

            # gradients
            g_fc_w = h.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            g_h = g_logits @ fc_w.T  # (batch, F)

            # max pool gradient: route to max positions
            # recompute conv output to know max positions
            conv_out = np.zeros((len(idx), d - K + 1, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += xb[:, k:k + d - K + 1] * conv_w[f, k]
                conv_out[:, :, f] += conv_b[f]
            relu_mask = (conv_out > 0).astype(np.float32)
            # max pool mask
            max_vals = conv_out.max(axis=1, keepdims=True)
            max_mask = (conv_out == max_vals).astype(np.float32)
            # combine: g_conv = g_h[:, None, :] * max_mask * relu_mask
            g_conv = g_h[:, None, :] * max_mask * relu_mask  # (batch, d-K+1, F)

            # conv gradients
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                g_conv_b[f] = g_conv[:, :, f].sum()
                for k in range(K):
                    g_conv_w[f, k] = (g_conv[:, :, f] * xb[:, k:k + d - K + 1]).sum()
            g_conv_w += L2 * conv_w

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
        f.write(struct.pack("<5i", MAGIC, d, F, K, C))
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
/* label-cnn1d infer.c: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic, d, F, K, C; mean[d], std[d]; conv_w[F][K], conv_b[F]; fc_w[F][C], fc_b[C]. */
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
    if (d != 64 || F != 16 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2 * d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *h = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];
        // conv1d valid
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += xn[t + kk] * w[kk];
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f];
            for (int t = 1; t < out_len; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) maxv = v;
            }
            h[f] = maxv;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += h[f] * fc_w[f * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```