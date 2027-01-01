```hypothesis
Family: label-cnn1d. A tiny 1D CNN (16 filters, kernel 5, ReLU, global max-pool, linear) exploits local temporal structure (spikes, level shifts, frequency changes) that per-byte linear models miss. The model has ~1k parameters, trains in seconds, and adds only a few hundred FLOPs/item. If dev accuracy does not exceed label-linear by ≥1 pp, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly detection).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score → Conv1D(16 filters, kernel=5, padding=same) → ReLU
→ GlobalMaxPool → Linear(2). Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights file: magic 0x434E4E31, d, C, F, K; float32 mean[d], std[d], W_conv[F][K], b_conv[F],
W_lin[F][C], b_lin[C] (all little-endian)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
F = 16          # number of filters
K = 5           # kernel size (odd)
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 1

PAD = K // 2    # padding for 'same'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position normalization (fixed from full training set)
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std               # (n, d)
    Xn = Xn.astype(np.float32)

    # He initialization for ReLU
    rng = np.random.default_rng(SEED)
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), size=(F, K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin  = (rng.normal(0, math.sqrt(2.0 / F), size=(F, C))).astype(np.float32)
    b_lin  = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Pre-allocate window view for speed
    from numpy.lib.stride_tricks import sliding_window_view

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                   # (B, d)
            yy = y[idx]
            B = x.shape[0]

            # Forward
            # Pad: (B, d + 2*pad)
            x_pad = np.pad(x, ((0,0), (PAD, PAD)), mode='constant')
            # Windows: (B, d, K)
            windows = sliding_window_view(x_pad, K, axis=1)
            # Conv: (B, d, F)
            conv = np.einsum('bdk,fk->bdf', windows, W_conv) + b_conv
            relu = np.maximum(conv, 0)
            # Global max pool: (B, F)
            pool = np.max(relu, axis=1)
            # Linear: (B, C)
            logits = pool @ W_lin + b_lin

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = (probs / B).astype(np.float32)    # (B, C)

            # Backward
            dW_lin = pool.T @ dlogits + L2 * W_lin       # (F, C)
            db_lin = dlogits.sum(axis=0)                 # (C,)
            dpool = dlogits @ W_lin.T                    # (B, F)

            # Max-pool gradient: route to argmax positions
            argmax = np.argmax(relu, axis=1)             # (B, F)
            mask = np.zeros_like(relu)
            mask[np.arange(B)[:,None], argmax, np.arange(F)] = 1.0
            drelu = mask * dpool[:, None, :]             # (B, d, F)

            # ReLU gradient
            dconv = drelu * (conv > 0)

            # Conv gradients
            dW_conv = np.einsum('bdk,bdf->fk', windows, dconv) + L2 * W_conv
            db_conv = dconv.sum(axis=(0,1))

            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights file
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, C, F, K)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0/1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, C, F, K
 *   float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C] */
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
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || d != 64 || K % 2 == 0 || F <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    int PAD = K / 2;
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin  = b_conv + F;
    const float *b_lin  = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_buf = malloc(sizeof(float) * (d + 2 * PAD));
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize into padded buffer (zero-padded = mean-padded after normalization)
        for (int j = 0; j < PAD; j++) in_buf[j] = 0.0f;
        for (int j = 0; j < d; j++) in_buf[PAD + j] = (xi[j] - mean[j]) / std[j];
        for (int j = 0; j < PAD; j++) in_buf[d + PAD + j] = 0.0f;

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + (long)f * K;
            float bf = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) sum += in_buf[t + kk] * wf[kk];
                conv_out[(long)t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[(long)t * F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float s = b_lin[c];
            for (int f = 0; f < F; f++) s += pool[f] * W_lin[(long)f * C + c];
            scores[c] = s;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(in_buf); free(conv_out); free(pool); free(scores);
    if (x) free(x);
    return 0;
}
```