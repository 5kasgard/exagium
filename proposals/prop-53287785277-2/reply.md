```hypothesis
Family: label-tcnn (tiny 1D CNN with byte embeddings, ReLU, global max-pooling, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear model on independent bytes cannot capture. A small CNN with kernel size 3 learns local feature detectors; max-pooling provides translation invariance and non-linearity. With only ~10k parameters it stays fast and deterministic.
Failure signal: If dev accuracy does not exceed label-linear by >1% (absolute) or inference cost per item exceeds 2x label-linear.
```

```python
"""label-tcnn: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: byte embedding (8-dim) -> 1D conv (16 filters, kernel 3, padding 1) -> ReLU -> global max pool -> linear (2 classes).
Deterministic (seed 1), Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights layout (little-endian):
  int32 magic=0x54434E31, d, emb_dim, n_filters, ksize, C
  float32 emb[256][emb_dim]
  float32 conv_w[n_filters][emb_dim][ksize]
  float32 conv_b[n_filters]
  float32 lin_w[n_filters][C]
  float32 lin_b[C]
"""
import json, math, struct, sys

import numpy as np

EMB_DIM = 8
N_FILTERS = 16
KSIZE = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54434E31  # 'TCN1'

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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (256, EMB_DIM)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (N_FILTERS, EMB_DIM, KSIZE)) * math.sqrt(6.0 / (EMB_DIM * KSIZE))).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    lin_w = (rng.uniform(-1, 1, (N_FILTERS, C)) * math.sqrt(6.0 / N_FILTERS)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    # Precompute padded indices for convolution (padding=1)
    # For each position j in 0..63, we need indices j-1, j, j+1 (clamped to 0..63)
    # We'll handle padding in the forward pass by using zero embeddings for out-of-bounds.

    def forward(X_batch):
        # X_batch: (b, d) uint8
        b = X_batch.shape[0]
        # Embedding lookup: (b, d, EMB_DIM)
        emb_seq = emb[X_batch]  # (b, d, EMB_DIM)
        # Convolution with padding=1: output (b, d, N_FILTERS)
        conv_out = np.zeros((b, d, N_FILTERS), dtype=np.float32)
        for f in range(N_FILTERS):
            # kernel weights: (EMB_DIM, KSIZE)
            kw = conv_w[f]  # (EMB_DIM, 3)
            kb = conv_b[f]
            # We'll compute for each position
            # Vectorized over batch and channels
            # Pad emb_seq with zeros on both sides along time axis
            padded = np.pad(emb_seq, ((0,0),(1,1),(0,0)), mode='constant')  # (b, d+2, EMB_DIM)
            # For each of the 3 kernel positions
            for k in range(KSIZE):
                # slice: (b, d, EMB_DIM)
                sl = padded[:, k:k+d, :]
                # multiply with kw[:, k] and sum over EMB_DIM
                conv_out[:, :, f] += np.sum(sl * kw[:, k], axis=2)
            conv_out[:, :, f] += kb
        # ReLU
        relu_out = np.maximum(conv_out, 0.0)
        # Global max pool over time (axis=1) -> (b, N_FILTERS)
        pool_out = np.max(relu_out, axis=1)
        # Linear
        logits = pool_out @ lin_w + lin_b  # (b, C)
        return logits, pool_out, relu_out, emb_seq

    def softmax_grad(logits, y_batch):
        # logits: (b, C), y_batch: (b,)
        b = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_batch] -= 1.0
        return (probs / b).astype(np.float32)  # dL/dlogits

    t = 0
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X[idx]
            yb = y[idx]

            logits, pool_out, relu_out, emb_seq = forward(Xb)
            g_logits = softmax_grad(logits, yb)  # (b, C)

            # Gradients for linear layer
            g_lin_w = pool_out.T @ g_logits  # (N_FILTERS, C)
            g_lin_b = g_logits.sum(axis=0)   # (C,)

            # Gradient through max pool
            g_pool = g_logits @ lin_w.T  # (b, N_FILTERS)
            # Gradient through ReLU and max pool: need argmax positions
            # For each filter, find positions where max occurred (first max)
            g_relu = np.zeros_like(relu_out)  # (b, d, N_FILTERS)
            for f in range(N_FILTERS):
                max_pos = np.argmax(relu_out[:, :, f], axis=1)  # (b,)
                g_relu[np.arange(b), max_pos, f] = g_pool[:, f]

            # Gradient through convolution
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            g_emb_seq = np.zeros_like(emb_seq)  # (b, d, EMB_DIM)

            for f in range(N_FILTERS):
                kw = conv_w[f]
                g_kw = np.zeros_like(kw)
                g_kb = 0.0
                # padded emb_seq
                padded = np.pad(emb_seq, ((0,0),(1,1),(0,0)), mode='constant')
                g_padded = np.zeros_like(padded)
                for k in range(KSIZE):
                    sl = padded[:, k:k+d, :]  # (b, d, EMB_DIM)
                    g_sl = g_relu[:, :, f:f+1]  # (b, d, 1)
                    # gradient wrt kernel weights
                    g_kw[:, k] = np.sum(sl * g_sl, axis=(0,1))
                    # gradient wrt input embeddings
                    g_padded[:, k:k+d, :] += g_sl * kw[:, k]
                g_conv_w[f] = g_kw
                g_conv_b[f] = np.sum(g_relu[:, :, f])
                # Remove padding from g_padded to get g_emb_seq
                g_emb_seq += g_padded[:, 1:1+d, :]

            # Gradient wrt embedding table
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, Xb.ravel(), g_emb_seq.reshape(-1, EMB_DIM))

            # Add L2 regularization gradients
            g_emb += L2 * emb
            g_conv_w += L2 * conv_w
            g_lin_w += L2 * lin_w

            grads = [g_emb, g_conv_w, g_conv_b, g_lin_w, g_lin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<6i", MAGIC, d, EMB_DIM, N_FILTERS, KSIZE, C)
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tcnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 24 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], emb_dim = hd[2], n_filters = hd[3], ksize = hd[4], C = hd[5];
    if (d != 64 || emb_dim != 8 || n_filters != 16 || ksize != 3 || C != 2) {
        fprintf(stderr, "unexpected architecture dims\n"); return 3;
    }
    long expected = 24
        + 256L * emb_dim * 4
        + n_filters * emb_dim * ksize * 4
        + n_filters * 4
        + n_filters * C * 4
        + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * emb_dim;
    const float *conv_b = conv_w + n_filters * emb_dim * ksize;
    const float *lin_w = conv_b + n_filters;
    const float *lin_b = lin_w + n_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_seq = malloc(d * emb_dim * sizeof(float));
    float *conv_out = malloc(d * n_filters * sizeof(float));
    float *pool_out = malloc(n_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * emb_dim;
            float *dst = emb_seq + j * emb_dim;
            for (int c = 0; c < emb_dim; c++) dst[c] = e[c];
        }

        // Convolution with padding=1
        for (int f = 0; f < n_filters; f++) {
            const float *kw = conv_w + f * emb_dim * ksize;
            float bias = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = bias;
                for (int kk = 0; kk < ksize; kk++) {
                    int idx = j - 1 + kk; // padding=1
                    if (idx >= 0 && idx < d) {
                        const float *e = emb_seq + idx * emb_dim;
                        const float *w = kw + kk * emb_dim;
                        for (int c = 0; c < emb_dim; c++) sum += e[c] * w[c];
                    }
                }
                conv_out[j * n_filters + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global max pool over time
        for (int f = 0; f < n_filters; f++) {
            float maxv = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j * n_filters + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < n_filters; f++) sum += pool_out[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_seq); free(conv_out); free(pool_out); free(logits);
    return 0;
}
```