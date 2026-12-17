```hypothesis
The anomaly task involves 64-sample temporal sequences where anomalies (spike, level shift, frequency change) manifest as local patterns. A small 1D CNN (kernel=3, 8 filters) with global max pooling can capture these local dependencies, which a per-position linear model misses. The model has ~200 parameters, trains fast, and inference is a few hundred FLOPs. If it does not beat label-linear on dev accuracy, either the anomalies are not locally structured or the model is too constrained.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(kernel=3, filters=8, padding=1) -> ReLU -> GlobalMaxPool -> Linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic (seed=1)."""
import json, math, struct, sys

import numpy as np

KERNEL = 3
FILTERS = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E4E31  # "CNN1" in little-endian byte order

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
    assert d == 64
    rng = np.random.default_rng(SEED)

    # Per-position normalization (z-score)
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # Parameters
    # Conv: W_conv[F, K], b_conv[F]
    W_conv = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    # FC: W_fc[C, F], b_fc[C]
    W_fc = (rng.uniform(-1, 1, (C, FILTERS)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    pad = KERNEL // 2
    X_pad = np.pad(Xn, ((0,0), (pad, pad)), mode='constant')  # (n, d+2)

    def forward(Xb):
        # Xb: (batch, d)
        batch = Xb.shape[0]
        Xb_pad = np.pad(Xb, ((0,0), (pad, pad)), mode='constant')
        # Conv: (batch, d, FILTERS)
        conv_out = np.zeros((batch, d, FILTERS), np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                conv_out[:, :, f] += Xb_pad[:, k:k+d] * W_conv[f, k]
            conv_out[:, :, f] += b_conv[f]
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pool
        pool_out = relu_out.max(axis=1)  # (batch, FILTERS)
        # Linear
        scores = pool_out @ W_fc.T + b_fc  # (batch, C)
        return conv_out, relu_out, pool_out, scores

    def softmax_grad(scores, yy):
        # scores: (batch, C), yy: (batch,)
        batch = scores.shape[0]
        scores = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(batch), yy] -= 1.0
        return (probs / batch).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = Xn[idx], y[idx]
            conv_out, relu_out, pool_out, scores = forward(Xb)
            g_scores = softmax_grad(scores, yb)  # (batch, C)

            # FC gradients
            g_W_fc = g_scores.T @ pool_out + L2 * W_fc
            g_b_fc = g_scores.sum(axis=0)
            g_pool = g_scores @ W_fc  # (batch, FILTERS)

            # Max pool gradient: route to max positions
            g_relu = np.zeros_like(relu_out)
            max_pos = np.argmax(relu_out, axis=1)  # (batch, FILTERS)
            for b in range(len(yb)):
                for f in range(FILTERS):
                    g_relu[b, max_pos[b, f], f] = g_pool[b, f]

            # ReLU gradient
            g_conv = g_relu * (conv_out > 0)

            # Conv gradients
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            # For each filter and kernel offset
            for f in range(FILTERS):
                for k in range(KERNEL):
                    # Xb_pad[:, k:k+d] * g_conv[:, :, f] summed over batch and time
                    g_W_conv[f, k] = np.sum(X_pad[idx, k:k+d] * g_conv[:, :, f]) + L2 * W_conv[f, k]
                g_b_conv[f] = np.sum(g_conv[:, :, f])

            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Format: magic, d, KERNEL, FILTERS, C (all int32)
    # Then float32 arrays: mean[d], std[d], W_conv[FILTERS*KERNEL], b_conv[FILTERS], W_fc[C*FILTERS], b_fc[C]
    out = struct.pack("<5i", MAGIC, d, KERNEL, FILTERS, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte class (0/1). */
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
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int pad = K / 2;
    long expected = 20L + 4L * (d + d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_pad = malloc(sizeof(float) * (d + 2*pad));
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and pad
        for (int j = 0; j < pad; j++) in_pad[j] = 0.0f;
        for (int j = 0; j < d; j++) {
            float val = (xi[j] - mean[j]) / std[j];
            in_pad[pad + j] = val;
        }
        for (int j = 0; j < pad; j++) in_pad[d + pad + j] = 0.0f;

        // Conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float bias = b_conv[f];
            for (int p = 0; p < d; p++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    sum += in_pad[p + kk] * w[kk];
                }
                conv_out[p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < d; p++) {
                float v = conv_out[p * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            const float *w = W_fc + c * F;
            for (int f = 0; f < F; f++) sum += pool_out[f] * w[f];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```