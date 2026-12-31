```hypothesis
Family: featconv1d – a tiny 1D convolutional network (16 filters, kernel 3, ReLU, global average pooling, linear head) on per-position normalized bytes.  
Why: anomalies are local (spikes, level shifts, frequency changes); convolution captures these patterns with translation invariance, while pooling and a linear head keep inference extremely cheap (≈3k multiply-adds).  
Failure sign: dev accuracy ≤ label-linear (≈0.9695) or instructions/item > 10k.
```

```python
"""featconv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x434F4E56, d, F, K, C; float32 norm_table[d][256], W_conv[F][K], b_conv[F], W_lin[C][F], b_lin[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000
F = 16          # number of filters
K = 3           # kernel size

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
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position normalization tables (float32)
    norm_table = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        col = X_bytes[:, j].astype(np.float64)
        mu, sd = col.mean(), col.std() or 1.0
        norm_table[j] = ((np.arange(256) - mu) / sd).astype(np.float32)

    # Normalized training data (n, d)
    X_norm = norm_table[np.arange(d), X_bytes.T].T  # (n, d)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    # Conv: (K, F) -> we store as (F, K) for inference convenience
    W_conv = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / K)).astype(np.float32).T  # (F, K)
    b_conv = np.zeros(F, dtype=np.float32)
    # Linear: (C, F)
    W_lin = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32).T  # (C, F)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute patch indices for fast patch extraction
    # patches: (n, d, K) with zero padding
    # We'll compute on the fly in batches to save memory.

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (B, d)
            yy = y[idx]              # (B,)
            B = x.shape[0]

            # Extract patches (B, d, K)
            patches = np.zeros((B, d, K), dtype=np.float32)
            patches[:, :, 1] = x                    # center
            patches[:, 1:, 0] = x[:, :-1]           # left
            patches[:, :-1, 2] = x[:, 1:]           # right

            # Forward
            conv_out = np.einsum('bdk,fk->bdf', patches, W_conv) + b_conv  # (B, d, F)
            relu_out = np.maximum(conv_out, 0)
            pool = relu_out.mean(axis=1)            # (B, F)
            logits = pool @ W_lin.T + b_lin         # (B, C)

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B                     # (B, C)

            # Gradients
            dW_lin = dlogits.T @ pool + L2 * W_lin   # (C, F)
            db_lin = dlogits.sum(axis=0)             # (C)
            dpool = dlogits @ W_lin                  # (B, F)

            drelu_out = dpool[:, None, :] / d        # (B, d, F)
            dconv_out = drelu_out * (conv_out > 0)   # (B, d, F)

            dW_conv = np.einsum('bdk,bdf->fk', patches, dconv_out) + L2 * W_conv  # (F, K)
            db_conv = dconv_out.sum(axis=(0, 1))      # (F)

            grads = [dW_conv, db_conv, dW_lin, db_lin]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434F4E56  # "CONV"
    header = struct.pack("<5i", magic, d, F, K, C)
    out = header
    out += norm_table.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* featconv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 3 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    /* Expected size: header(20) + norm_table(d*256*4) + W_conv(F*K*4) + b_conv(F*4) + W_lin(C*F*4) + b_lin(C*4) */
    long expected = 20L + (long)d * 256 * 4 + (long)F * K * 4 + (long)F * 4 + (long)C * F * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *norm_table = (const float *)(wb + 20);
    const float *W_conv = (const float *)(wb + 20 + (long)d * 256 * 4);
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float norm[64];
    float pool_sum[16];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Normalize */
        for (int j = 0; j < d; j++) {
            norm[j] = norm_table[j * 256 + xi[j]];
        }

        /* Convolution + ReLU + accumulate for global average pooling */
        for (int f = 0; f < F; f++) pool_sum[f] = 0.0f;

        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float acc = b_conv[f];
                /* kernel indices: 0=left, 1=center, 2=right */
                if (j > 0)     acc += norm[j - 1] * W_conv[f * K + 0];
                acc += norm[j] * W_conv[f * K + 1];
                if (j + 1 < d) acc += norm[j + 1] * W_conv[f * K + 2];
                if (acc > 0.0f) pool_sum[f] += acc;
            }
        }

        /* Global average pooling */
        for (int f = 0; f < F; f++) pool_sum[f] /= d;

        /* Linear layer */
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int f = 0; f < F; f++) acc += pool_sum[f] * W_lin[c * F + f];
            scores[c] = acc;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```