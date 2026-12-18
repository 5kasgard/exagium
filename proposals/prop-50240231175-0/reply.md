```hypothesis
Family: label-tcn1 (tiny 1D temporal convolutional network).
Why: Anomalies are local (spikes) or spectral (frequency shifts) in 64-sample windows. A 1D CNN with 8 filters of size 3 on per-position z-scored features captures such patterns non-linearly, while adding only ~300 parameters and ~2k FLOPs/item over label-linear.
Failure signal: Dev accuracy ≤ label-linear (≈0.95) or instructions/item > 2× label-linear.
```

```python
"""label-tcn1: Tiny 1D CNN for fixed-size ordinal byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(1->8, k=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(8->C).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic (seed=1)."""
import json, math, os, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FILTERS, KERNEL_SIZE = 8, 3
MAGIC = 0x54434E31  # "TCN1"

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
    C = card["classes"]
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Per-position z-score
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((X - mean) / std).astype(np.float32)  # (n, d)
    # Model parameters
    rng = np.random.default_rng(SEED)
    # Conv weights: (n_filters, kernel_size)
    conv_w = (rng.uniform(-1, 1, (N_FILTERS, KERNEL_SIZE)) *
              math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    # Linear weights: (C, n_filters)
    lin_w = (rng.uniform(-1, 1, (C, N_FILTERS)) *
             math.sqrt(6.0 / N_FILTERS)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    # Pre-padded Z for conv (will be re-padded per batch)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (b, d)
            yy = y[idx]         # (b,)
            b = z.shape[0]
            # Pad
            z_pad = np.pad(z, ((0, 0), (1, 1)), mode='constant')  # (b, d+2)
            # Forward conv
            conv_out = np.zeros((b, d, N_FILTERS), np.float32)
            for f in range(N_FILTERS):
                conv_out[:, :, f] = (conv_b[f] +
                                     z_pad[:, 0:d]   * conv_w[f, 0] +
                                     z_pad[:, 1:d+1] * conv_w[f, 1] +
                                     z_pad[:, 2:d+2] * conv_w[f, 2])
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max pool
            pool = relu_out.max(axis=1)  # (b, n_filters)
            # Linear
            logits = pool @ lin_w.T + lin_b  # (b, C)
            # Softmax cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            probs /= b  # (b, C)
            # Backward linear
            d_lin_w = probs.T @ pool + L2 * lin_w
            d_lin_b = probs.sum(axis=0)
            d_pool = probs @ lin_w  # (b, n_filters)
            # Backward ReLU
            d_relu = d_pool[:, None, :] * (conv_out > 0)  # (b, d, n_filters)
            # Backward conv
            d_conv_w = np.zeros_like(conv_w)
            d_conv_b = np.zeros_like(conv_b)
            for f in range(N_FILTERS):
                df = d_relu[:, :, f]
                d_conv_b[f] = df.sum()
                d_conv_w[f, 0] = np.sum(df * z_pad[:, 0:d])   + L2 * conv_w[f, 0]
                d_conv_w[f, 1] = np.sum(df * z_pad[:, 1:d+1]) + L2 * conv_w[f, 1]
                d_conv_w[f, 2] = np.sum(df * z_pad[:, 2:d+2]) + L2 * conv_w[f, 2]
            grads = [d_conv_w, d_conv_b, d_lin_w, d_lin_b]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Save weights
    # Header: magic, d, n_filters, kernel_size, C
    header = struct.pack("<5i", MAGIC, d, N_FILTERS, KERNEL_SIZE, C)
    # Floats: mean[d], std[d], conv_w[n_filters*kernel_size], conv_b[n_filters], lin_w[C*n_filters], lin_b[C]
    float_arrays = [
        mean, std,
        conv_w.ravel(order='C'), conv_b,
        lin_w.ravel(order='C'), lin_b
    ]
    blob = header + b"".join(arr.astype("<f4").tobytes() for arr in float_arrays)
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (argmax). */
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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t*)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_filters = hd[2], ksize = hd[3], C = hd[4];
    if (d != 64 || n_filters != 8 || ksize != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L*(2*d + n_filters*ksize + n_filters + C*n_filters + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *p = (const float*)(hd + 5);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *conv_w = p; p += n_filters * ksize;
    const float *conv_b = p; p += n_filters;
    const float *lin_w  = p; p += C * n_filters;
    const float *lin_b  = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = (float*)malloc(d * sizeof(float));
    float *conv_out = (float*)malloc(d * n_filters * sizeof(float));
    float *pool = (float*)malloc(n_filters * sizeof(float));
    float *scores = (float*)malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // z-score
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];
        // Conv1D with padding=1 (zero)
        for (int f = 0; f < n_filters; f++) {
            const float *w = conv_w + f * ksize;
            float b = conv_b[f];
            // position 0: pad left = 0
            conv_out[0 * n_filters + f] = b + z[0]*w[1] + z[1]*w[2];
            // positions 1..d-2
            for (int j = 1; j < d-1; j++)
                conv_out[j * n_filters + f] = b + z[j-1]*w[0] + z[j]*w[1] + z[j+1]*w[2];
            // position d-1: pad right = 0
            conv_out[(d-1) * n_filters + f] = b + z[d-2]*w[0] + z[d-1]*w[1];
        }
        // ReLU + Global Max Pool
        for (int f = 0; f < n_filters; f++) {
            float mx = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j * n_filters + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx > 0 ? mx : 0;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float s = lin_b[c];
            for (int f = 0; f < n_filters; f++) s += pool[f] * lin_w[c * n_filters + f];
            scores[c] = s;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```