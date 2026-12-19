```hypothesis
Family: label-cnn1d (small 1D CNN with 8 filters of width 3, ReLU, global max pooling, linear head).
Why: Anomalies are local patterns (spikes, level shifts, frequency changes) that a linear model cannot capture; a tiny CNN learns local detectors and pools them, adding only ~180 float32 weights and ~2k FLOPs/item.
Failure signal: Dev accuracy does not exceed label-linear by ≥1% (i.e., ≤ label-linear + 0.01).
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 3e-3, 1e-4, 64, 100
N_FILTERS, KERNEL_SIZE = 8, 3
NUM_CLASSES = 2
MAGIC = 0x434E4E31  # 'CNN1' little-endian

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

    # Per-position normalization
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    X_norm = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # He initialization
    fan_in_conv = KERNEL_SIZE
    bound_conv = math.sqrt(6.0 / fan_in_conv)
    conv_w = rng.uniform(-bound_conv, bound_conv, (N_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)

    fan_in_fc = N_FILTERS
    bound_fc = math.sqrt(6.0 / fan_in_fc)
    fc_w = rng.uniform(-bound_fc, bound_fc, (N_FILTERS, NUM_CLASSES)).astype(np.float32)
    fc_b = np.zeros(NUM_CLASSES, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    mom1 = [np.zeros_like(p) for p in params]
    mom2 = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute padded windows view for each batch? We'll do per batch.
    from numpy.lib.stride_tricks import sliding_window_view

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_norm[idx]          # (B, d)
            yb = y[idx]               # (B,)
            B = xb.shape[0]

            # Pad and sliding windows
            xb_pad = np.pad(xb, ((0,0),(1,1)), mode='constant')  # (B, d+2)
            windows = sliding_window_view(xb_pad, KERNEL_SIZE, axis=1)  # (B, d, KERNEL_SIZE)

            # Forward
            conv_out = np.einsum('bdk,ko->bdo', windows, conv_w) + conv_b  # (B, d, N_FILTERS)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)  # (B, N_FILTERS)
            logits = pool_out @ fc_w + fc_b  # (B, NUM_CLASSES)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B  # (B, NUM_CLASSES)

            # Backprop
            dfc_w = pool_out.T @ dlogits + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpool = dlogits @ fc_w.T  # (B, N_FILTERS)
            drelu = dpool[:, None, :] * (conv_out > 0)  # (B, d, N_FILTERS)
            dconv_w = np.einsum('bdk,bdo->ko', windows, drelu) + L2 * conv_w
            dconv_b = drelu.sum(axis=(0,1))

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = mom1[i], mom2[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Order: mu[d], sd[d], conv_w[N_FILTERS, KERNEL_SIZE], conv_b[N_FILTERS], fc_w[N_FILTERS, NUM_CLASSES], fc_b[NUM_CLASSES]
    header = struct.pack("<5i", MAGIC, d, N_FILTERS, KERNEL_SIZE, NUM_CLASSES)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class per record (4-byte LE length + byte). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], n_filters = hd[2], kernel = hd[3], n_classes = hd[4];
    if (d != 64 || n_filters != 8 || kernel != 3 || n_classes != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    size_t expected = 20 + 4 * (2*d + n_filters*kernel + n_filters + n_filters*n_classes + n_classes);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mu = p; p += d;
    const float *sd = p; p += d;
    const float *conv_w = p; p += n_filters * kernel;
    const float *conv_b = p; p += n_filters;
    const float *fc_w = p; p += n_filters * n_classes;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float x_norm[64];
    float pad[66];
    float conv_out[64];  // per filter, reused
    float pool_max[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mu[j]) / sd[j];
        // pad with zeros
        pad[0] = 0.0f;
        memcpy(pad + 1, x_norm, d * sizeof(float));
        pad[d + 1] = 0.0f;

        // For each filter, compute conv and max
        for (int f = 0; f < n_filters; f++) {
            float maxv = -1e30f;
            const float *wf = conv_w + f * kernel;
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                sum += pad[j]   * wf[0];
                sum += pad[j+1] * wf[1];
                sum += pad[j+2] * wf[2];
                if (sum > maxv) maxv = sum;
            }
            pool_max[f] = maxv > 0.0f ? maxv : 0.0f;  // ReLU
        }
        // Linear layer
        for (int c = 0; c < n_classes; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < n_filters; f++) sum += pool_max[f] * fc_w[f * n_classes + c];
            scores[c] = sum;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```