```hypothesis
Family anocnn: a tiny 1D CNN on per-position z-scored byte embeddings. The fixed embeddings capture the sinusoid's non-stationary statistics; the CNN (8 filters, width 3) detects local anomalies (spikes, shifts, frequency changes) with global max pooling and a linear head. Only ~50 learned parameters plus 64×256 fixed embeddings. If it does not beat label-linear, anomalies are not locally separable or the fixed embeddings discard phase information.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
D = 1          # embedding dimension (fixed, not learned)
K = 8          # number of conv filters
W = 3          # filter width (odd)
C = 2          # classes
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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

    # Load all training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split: last 20% for validation (tuning), first 80% for training
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    train_idx, val_idx = idx[:split], idx[split:]

    # Compute per-position mean/std on the FULL training set (for final embeddings)
    # For hyperparameter selection we would use only train_idx, but we fix hyperparams.
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    # Build fixed embedding tables: for each position j, 256 values -> (v - mu[j]) / sd[j]
    emb_table = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        emb_table[j] = (np.arange(256, dtype=np.float32) - mu[j]) / sd[j]

    # Embed all data
    X_emb = emb_table[np.arange(d), X_bytes.T].T  # (n, d, D) with D=1
    X_emb = X_emb.reshape(n, d, D)

    # Initialize learned parameters
    rng = np.random.default_rng(SEED)
    # Conv weights: (K, D, W)
    conv_w = (rng.uniform(-1, 1, (K, D, W)) * math.sqrt(6.0 / (D * W))).astype(np.float32)
    conv_b = np.zeros(K, dtype=np.float32)
    # Linear weights: (K, C)
    lin_w = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Training loop
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))
    for epoch in range(epochs):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx_batch = train_idx[order[s:s+BATCH]]
            x = X_emb[idx_batch]          # (B, d, D)
            yy = y[idx_batch]             # (B,)

            # Forward
            # Conv: (B, d, K)
            B = x.shape[0]
            pad = W // 2
            x_pad = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
            conv_out = np.zeros((B, d, K), dtype=np.float32)
            for k in range(K):
                for w in range(W):
                    conv_out[:, :, k] += x_pad[:, w:w+d, 0] * conv_w[k, 0, w]
            conv_out += conv_b
            # ReLU
            h = np.maximum(conv_out, 0)
            # Global max pooling over time
            pool = h.max(axis=1)          # (B, K)
            # Linear
            scores = pool @ lin_w + lin_b # (B, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_scores = probs / B        # (B, C)

            # Backward linear
            grad_lin_w = pool.T @ grad_scores + L2 * lin_w
            grad_lin_b = grad_scores.sum(axis=0)
            grad_pool = grad_scores @ lin_w.T  # (B, K)

            # Backward max pooling
            # grad_h has same shape as h, zero except at max positions
            grad_h = np.zeros_like(h)
            for b in range(B):
                for k in range(K):
                    max_pos = np.argmax(h[b, :, k])
                    grad_h[b, max_pos, k] = grad_pool[b, k]

            # Backward ReLU
            grad_conv = grad_h * (conv_out > 0)

            # Backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                for w in range(W):
                    grad_conv_w[k, 0, w] = np.sum(x_pad[:, w:w+d, 0] * grad_conv[:, :, k]) + L2 * conv_w[k, 0, w]
                grad_conv_b[k] = np.sum(grad_conv[:, :, k])

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # After training, write weights.bin
    # Format: magic, d, K, W, C, D; then emb_table (d*256*D floats), conv_w (K*D*W), conv_b (K), lin_w (K*C), lin_b (C)
    magic = 0x414E4F43  # "ANOC"
    header = struct.pack("<6i", magic, d, K, W, C, D)
    # Flatten in order
    out = header
    out += emb_table.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 24 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], W = hd[3], C = hd[4], D = hd[5];
    if (C < 1 || C > 256 || D != 1 || W % 2 == 0 || W > d) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected size: header(24) + emb(d*256*D) + conv_w(K*D*W) + conv_b(K) + lin_w(K*C) + lin_b(C)
    long expected = 24L + 4L * ((long)d * 256 * D + (long)K * D * W + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(wb + 24);
    const float *conv_w = emb + (long)d * 256 * D;
    const float *conv_b = conv_w + (long)K * D * W;
    const float *lin_w = conv_b + K;
    const float *lin_b = lin_w + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * d * K);
    float *pool = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embed and convolve
        int pad = W / 2;
        for (int filt = 0; filt < K; filt++) {
            pool[filt] = -1e30f; // for max pooling
            for (int t = 0; t < d; t++) {
                float acc = conv_b[filt];
                for (int w = 0; w < W; w++) {
                    int idx = t + w - pad;
                    float val = 0.0f;
                    if (idx >= 0 && idx < d) {
                        val = emb[(long)idx * 256 + xi[idx]];
                    }
                    acc += val * conv_w[(long)filt * D * W + w];
                }
                conv_out[(long)t * K + filt] = acc > 0.0f ? acc : 0.0f; // ReLU
                if (conv_out[(long)t * K + filt] > pool[filt]) pool[filt] = conv_out[(long)t * K + filt];
            }
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            scores[c] = lin_b[c];
            for (int filt = 0; filt < K; filt++) {
                scores[c] += pool[filt] * lin_w[(long)filt * C + c];
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wb); free(x); free(conv_out); free(pool); free(scores);
    return 0;
}
```