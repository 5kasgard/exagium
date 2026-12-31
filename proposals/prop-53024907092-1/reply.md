```hypothesis
Family: label-tinyconv (per-position byte embeddings -> 1D conv with 8 filters of size 3 -> global average pooling -> linear).
Why: The anomaly patterns (spike, level shift, frequency change) create local temporal signatures that a small convolution can detect better than independent per-position linear models. The quantization to bytes preserves ordinal relationships, and per-position embeddings capture phase-dependent statistics of the sinusoid.
Failure indicator: If dev accuracy <= 0.9695 (linear baseline) or instructions per item > 20000, the model does not improve the frontier.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
E = 4          # embedding dimension
F = 8          # number of conv filters
K = 3          # kernel size
C = 2          # classes
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
SEED = 1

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
    assert card["classes"] == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # emb: (d, 256, E)
    emb = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)
    # conv_w: (F, E, K)
    conv_w = rng.normal(0, math.sqrt(2.0 / (E * K)), size=(F, E, K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # linear_w: (F, C)
    linear_w = rng.normal(0, math.sqrt(6.0 / (F + C)), size=(F, C)).astype(np.float32)
    linear_b = np.zeros(C, dtype=np.float32)

    params = [emb, conv_w, conv_b, linear_w, linear_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]          # (B, d)
            y_batch = y[idx]          # (B,)
            B = x_batch.shape[0]

            # Forward
            # Embedding lookup: (B, d, E)
            emb_batch = emb[np.arange(d), x_batch.T].transpose(1, 0, 2)
            # Pad for convolution (padding=1)
            padded = np.pad(emb_batch, ((0, 0), (1, 1), (0, 0)), mode='constant')
            # Build windows: (B, d, K, E)
            windows = np.stack([padded[:, i:i+K, :] for i in range(d)], axis=1)
            # Convolution: (B, d, F)
            conv_out = np.einsum('b d k e, f e k -> b d f', windows, conv_w) + conv_b
            # ReLU
            conv_out = np.maximum(conv_out, 0)
            # Global average pooling: (B, F)
            pool = conv_out.mean(axis=1)
            # Linear: (B, C)
            scores = pool @ linear_w + linear_b

            # Softmax cross-entropy
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            log_probs = np.log(probs[np.arange(B), y_batch] + 1e-12)
            loss = -log_probs.mean()
            # L2 regularization
            for p in params:
                loss += L2 * np.sum(p * p)

            # Backward
            dscores = probs.copy()
            dscores[np.arange(B), y_batch] -= 1
            dscores /= B

            # Linear gradients
            dlinear_w = pool.T @ dscores + 2 * L2 * linear_w
            dlinear_b = dscores.sum(axis=0)
            dpool = dscores @ linear_w.T                      # (B, F)

            # Pooling gradient (average over d positions)
            dconv_out = dpool[:, None, :] / d                 # (B, d, F)
            # ReLU mask
            dconv_out[conv_out == 0] = 0

            # Conv gradients
            dconv_w = np.einsum('b d f, b d k e -> f e k', dconv_out, windows) + 2 * L2 * conv_w
            dconv_b = dconv_out.sum(axis=(0, 1))

            # Window gradients
            dwindows = np.einsum('b d f, f e k -> b d k e', dconv_out, conv_w)  # (B, d, K, E)
            # Accumulate to padded embeddings
            dpadded = np.zeros_like(padded)
            for k in range(K):
                dpadded[:, k:k+d, :] += dwindows[:, :, k, :]
            # Remove padding
            demb_batch = dpadded[:, 1:-1, :]                  # (B, d, E)

            # Embedding gradients: scatter-add
            demb = np.zeros_like(emb)
            # For each position, we add demb_batch[b, pos, :] to demb[pos, x_batch[b, pos], :]
            # We can vectorize by flattening batch and position dimensions
            flat_idx = x_batch.reshape(-1)                    # (B*d,)
            flat_pos = np.repeat(np.arange(d), B)             # (B*d,)
            flat_grad = demb_batch.transpose(1, 0, 2).reshape(-1, E)  # (B*d, E)
            np.add.at(demb, (flat_pos, flat_idx), flat_grad)
            demb += 2 * L2 * emb

            grads = [demb, dconv_w, dconv_b, dlinear_w, dlinear_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic: 0x54434E31 ("TCN1")
    magic = 0x54434E31
    header = struct.pack("<6i", magic, d, E, F, K, C)
    # Flatten in order: emb, conv_w, conv_b, linear_w, linear_b
    emb_flat = emb.astype("<f4").tobytes()
    conv_w_flat = conv_w.astype("<f4").tobytes()
    conv_b_flat = conv_b.astype("<f4").tobytes()
    linear_w_flat = linear_w.astype("<f4").tobytes()
    linear_b_flat = linear_b.astype("<f4").tobytes()
    out = header + emb_flat + conv_w_flat + conv_b_flat + linear_w_flat + linear_b_flat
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
    if (nw < 24 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || E != 4 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected weight size
    long expected = 24
        + 4L * (d * 256 * E
              + F * E * K
              + F
              + F * C
              + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 6);
    float *emb = ptr; ptr += d * 256 * E;
    float *conv_w = ptr; ptr += F * E * K;
    float *conv_b = ptr; ptr += F;
    float *linear_w = ptr; ptr += F * C;
    float *linear_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *embeddings = malloc(d * E * sizeof(float));
    float pooled[8]; // F=8

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + (j * 256 + xi[j]) * E;
            for (int c = 0; c < E; c++) embeddings[j * E + c] = e[c];
        }

        // Convolution + ReLU + pooling sum
        for (int f = 0; f < F; f++) pooled[f] = 0.0f;

        for (int p = 0; p < d; p++) {
            for (int f = 0; f < F; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int pos_idx = p + kk - 1;
                    if (pos_idx >= 0 && pos_idx < d) {
                        const float *emb_vec = embeddings + pos_idx * E;
                        const float *w = conv_w + (f * E * K) + kk * E;
                        for (int c = 0; c < E; c++) acc += emb_vec[c] * w[c];
                    }
                }
                if (acc > 0.0f) pooled[f] += acc;
            }
        }

        // Average pooling
        for (int f = 0; f < F; f++) pooled[f] /= d;

        // Linear layer
        float scores[2] = {linear_b[0], linear_b[1]};
        for (int f = 0; f < F; f++) {
            scores[0] += pooled[f] * linear_w[f * C + 0];
            scores[1] += pooled[f] * linear_w[f * C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```