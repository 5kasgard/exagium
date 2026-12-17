```hypothesis
Family: label-cnn1d (1D CNN with global max pooling).  
Why: Anomalies (spike, level shift, frequency change) create local or global deviations in the 64-sample sinusoid. A small 1D CNN can learn translation-invariant filters that detect such patterns, while global max pooling aggregates the strongest responses. This should capture temporal structure better than the per-position linear model (label-linear) with far fewer parameters (≈200 vs 16k), yielding higher accuracy at lower CPU cost.  
Failure signal: If dev accuracy ≤ label-linear baseline (≈0.95) or instructions/item exceed 2× label-linear, the family does not improve the trade-off.
```

```python
"""1D CNN family for fixed-size byte sequences: python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score normalization -> 1D conv (16 filters, kernel=3, ReLU) -> global max pool -> linear (2 classes).
Deterministic (seed 1), Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x434E4E31, d, n_filters, kernel_size, C; float32 mean[d], std[d], conv_w[n_filters][kernel_size], conv_b[n_filters], fc_w[n_filters][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

N_FILTERS = 16
KERNEL_SIZE = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization statistics
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std  # (n, d)

    n = X_norm.shape[0]
    out_len = d - KERNEL_SIZE + 1  # 62

    # Initialize parameters
    # conv_w: (n_filters, kernel_size)
    fan_in = KERNEL_SIZE
    conv_w = rng.normal(0, math.sqrt(2.0 / fan_in), (N_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    # fc_w: (n_filters, C)
    fc_w = rng.uniform(-1, 1, (N_FILTERS, C)).astype(np.float32) * math.sqrt(6.0 / (N_FILTERS + C))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Z):
        # Z: (batch, d)
        batch = Z.shape[0]
        # Conv + ReLU
        conv_out = np.zeros((batch, N_FILTERS, out_len), np.float32)
        for f in range(N_FILTERS):
            for i in range(out_len):
                conv_out[:, f, i] = Z[:, i:i+KERNEL_SIZE] @ conv_w[f] + conv_b[f]
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pool
        pooled = conv_out.max(axis=2)  # (batch, n_filters)
        # Linear
        logits = pooled @ fc_w + fc_b  # (batch, C)
        return conv_out, pooled, logits

    def softmax_cross_entropy_grad(logits, y):
        # logits: (batch, C), y: (batch,)
        batch = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(batch), y] -= 1.0
        return probs / batch  # dL/dlogits

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Z = X_norm[idx]
            yy = y[idx]
            conv_out, pooled, logits = forward(Z)
            dlogits = softmax_cross_entropy_grad(logits, yy)  # (batch, C)

            # Gradients for fc
            dfc_w = pooled.T @ dlogits  # (n_filters, C)
            dfc_b = dlogits.sum(axis=0)  # (C,)

            # Gradient through pooling: only max positions get gradient
            dpool = dlogits @ fc_w.T  # (batch, n_filters)
            # Find max positions
            max_pos = conv_out.argmax(axis=2)  # (batch, n_filters)
            dconv = np.zeros_like(conv_out)
            for b in range(Z.shape[0]):
                for f in range(N_FILTERS):
                    dconv[b, f, max_pos[b, f]] = dpool[b, f]

            # Gradient for conv
            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for f in range(N_FILTERS):
                for i in range(out_len):
                    dconv_w[f] += (Z[:, i:i+KERNEL_SIZE].T @ dconv[:, f, i])
                dconv_b[f] = dconv[:, f].sum()

            grads = [dconv_w + L2 * conv_w, dconv_b + L2 * conv_b,
                     dfc_w + L2 * fc_w, dfc_b + L2 * fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434E4E31  # "CNN1"
    out = struct.pack("<5i", magic, d, N_FILTERS, KERNEL_SIZE, C)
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
/* 1D CNN inference for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: one byte class (0 or 1). */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], n_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || n_filters != 16 || kernel_size != 3 || C != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }

    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *conv_w = ptr; ptr += n_filters * kernel_size;
    float *conv_b = ptr; ptr += n_filters;
    float *fc_w = ptr; ptr += n_filters * C;
    float *fc_b = ptr; ptr += C;

    long expected = 20 + 4L * (2L * d + n_filters * kernel_size + n_filters + n_filters * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc(n_filters * (d - kernel_size + 1) * sizeof(float));
    float *pooled = malloc(n_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int out_len = d - kernel_size + 1;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv + ReLU, track max per filter
        for (int f = 0; f < n_filters; f++) {
            float max_val = -1e30f;
            for (int p = 0; p < out_len; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += norm[p + kk] * conv_w[f * kernel_size + kk];
                }
                float relu = sum > 0 ? sum : 0;
                conv_out[f * out_len + p] = relu;
                if (relu > max_val) max_val = relu;
            }
            pooled[f] = max_val;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < n_filters; f++) {
                sum += pooled[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```