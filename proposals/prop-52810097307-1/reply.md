```hypothesis
The anomaly detection task involves temporal patterns (spikes, level shifts, frequency changes) that a linear per-sample model may not capture well. A tiny 1D CNN with 8 filters of kernel size 3, global average pooling, and a linear classifier can learn local temporal features (e.g., edge detectors for spikes) while adding only ~50 parameters. This should improve accuracy over label-linear with negligible inference cost (≈1500 multiply-adds per window).
```

```python
"""CNN1D family for anomaly detection: 1D conv (kernel=3, 8 filters) -> ReLU -> global avg pool -> linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x434E4E31, d, k, F, C; float32 mean[d], std[d], conv_w[F][k], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
KERNEL = 3
FILTERS = 8
CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col_valid(x, k):  # x: (n, d) -> (n, d-k+1, k)
    n, d = x.shape
    out_d = d - k + 1
    col = np.lib.stride_tricks.as_strided(
        x, shape=(n, out_d, k), strides=(x.strides[0], x.strides[1], x.strides[1])
    )
    return col.copy()  # make contiguous


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, d)

    # parameters
    conv_w = rng.normal(0, math.sqrt(2.0 / (KERNEL * 1)), (FILTERS, KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, CLASSES)).astype(np.float32)
    fc_b = np.zeros(CLASSES, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (b, d)
        col = im2col_valid(Xb, KERNEL)  # (b, d-K+1, K)
        # conv: (b, d-K+1, K) @ (K, F) -> (b, d-K+1, F)
        conv_out = np.einsum("bik,kf->bif", col, conv_w) + conv_b  # (b, L, F)
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.mean(axis=1)  # (b, F)
        logits = pool_out @ fc_w + fc_b  # (b, C)
        return logits, (col, conv_out, relu_out, pool_out)

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient
        b = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(b), yb] -= 1.0
        return probs / b  # (b, C)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = Xn[idx], y[idx]
            logits, cache = forward(Xb)
            g = loss_grad(logits, yb)  # (b, C)

            # backprop
            col, conv_out, relu_out, pool_out = cache
            b, L, F = conv_out.shape

            # fc gradients
            g_fc_w = pool_out.T @ g + L2 * fc_w  # (F, C)
            g_fc_b = g.sum(axis=0)  # (C,)

            # pool gradient: (b, F)
            g_pool = g @ fc_w.T

            # relu gradient
            g_relu = g_pool[:, None, :] / L  # (b, 1, F) broadcast to (b, L, F)
            g_relu = g_relu * (conv_out > 0)

            # conv gradients
            g_conv_w = np.einsum("bik,bif->kf", col, g_relu) + L2 * conv_w  # (K, F)
            g_conv_b = g_relu.sum(axis=(0, 1))  # (F,)

            grads = [g_conv_w.T, g_conv_b, g_fc_w, g_fc_b]  # match param shapes
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, KERNEL, FILTERS, CLASSES)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* CNN1D inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }

    const int32_t *hdr = (const int32_t *)wb;
    if (hdr[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], K = hdr[2], F = hdr[3], C = hdr[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }

    const float *ptr = (const float *)(hdr + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *fc_w = ptr; ptr += F * C;
    const float *fc_b = ptr; ptr += C;

    size_t expected = 20 + (size_t)(d + d + F*K + F + F*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        // conv + ReLU + accumulate for global avg pool
        int L = d - K + 1;  // 62
        for (int f = 0; f < F; f++) pool[f] = 0.0f;
        for (int t = 0; t < L; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) sum += norm[t + kk] * conv_w[f * K + kk];
                if (sum > 0.0f) pool[f] += sum;
            }
        }
        for (int f = 0; f < F; f++) pool[f] /= L;

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```