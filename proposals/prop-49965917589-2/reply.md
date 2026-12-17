```hypothesis
The anomalies are local temporal disruptions (spike, level shift, frequency change) in a smooth noisy sinusoid. A tiny 1-D CNN with a few width-3 filters can learn matched filters for these patterns, capturing local shape that a per-position linear model misses. The model stays extremely cheap: ~1k FLOPs/window. If dev accuracy does not beat label-linear, the family is not suitable for this signal type.
```

```python
"""label-cnn1d: tiny 1-D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> 1-D conv (4 filters, kernel 3, pad=1) -> ReLU
-> global max pool -> logistic regression (2 classes).
Exported as: magic 0x434E4E31, d, C, F, K; float32 mean[d], std[d], W[F][K], b_conv[F], W_fc[F][C], b_fc[C].
Deterministic (seed 1), single thread, Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

FILTERS = 4
KERNEL = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    rng = np.random.default_rng(SEED)

    # per-position z-score
    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std
    X = X.astype(np.float32)[..., None]  # (n, d, 1)

    n = X.shape[0]
    # init weights
    W_conv = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_fc = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def conv1d(x):  # x: (n, d, 1) -> (n, d, F)
        n, d, _ = x.shape
        out = np.zeros((n, d, FILTERS), np.float32)
        pad = KERNEL // 2
        x_pad = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode='constant')
        for f in range(FILTERS):
            for k in range(KERNEL):
                out[:, :, f] += x_pad[:, k:k+d, 0] * W_conv[f, k]
            out[:, :, f] += b_conv[f]
        return out

    def forward(x):
        h = conv1d(x)
        h = np.maximum(h, 0)
        pooled = h.max(axis=1)  # (n, F)
        logits = pooled @ W_fc + b_fc
        return logits, h, pooled

    def softmax_grad(logits, y):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(y)), y] -= 1.0
        return (P / len(y)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, h, pooled = forward(xb)
            g = softmax_grad(logits, yb)  # (B, C)
            # fc grads
            g_W_fc = pooled.T @ g + L2 * W_fc
            g_b_fc = g.sum(axis=0)
            # pool grad: (B, F)
            g_pooled = g @ W_fc.T
            # ReLU grad
            g_h = np.zeros_like(h)
            for i in range(FILTERS):
                g_h[:, :, i] = (h[:, :, i] > 0) * g_pooled[:, i:i+1]
            # conv grads
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            pad = KERNEL // 2
            x_pad = np.pad(xb, ((0, 0), (pad, pad), (0, 0)), mode='constant')
            for f in range(FILTERS):
                for k in range(KERNEL):
                    g_W_conv[f, k] = (x_pad[:, k:k+xb.shape[1], 0] * g_h[:, :, f]).sum() + L2 * W_conv[f, k]
                g_b_conv[f] = g_h[:, :, f].sum()
            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # export
    out = struct.pack("<5i", MAGIC, d, C, FILTERS, KERNEL)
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
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes (z-scored per position). Output: one byte class (0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || K != 3 || F != 4) { fprintf(stderr, "unexpected arch\n"); return 3; }
    long expected = 20L + 4L*(2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + F*K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];
        // conv1d with padding=1
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float acc = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;
                    float val = (idx >= 0 && idx < d) ? xnorm[idx] : 0.0f;
                    acc += val * W_conv[f*K + kk];
                }
                conv_out[j*F + f] = acc > 0 ? acc : 0;
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f];
            for (int j = 1; j < d; j++) {
                float v = conv_out[j*F + f];
                if (v > m) m = v;
            }
            pooled[f] = m;
        }
        // fc
        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * W_fc[f*C + c];
            logits[c] = acc;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```