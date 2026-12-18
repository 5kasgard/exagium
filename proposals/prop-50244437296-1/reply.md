```hypothesis
Family: label-cnn1d — a tiny 1D CNN with shared byte embeddings.  
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; weight-sharing across the 64-sample window gives translation invariance and far fewer parameters than per-position lookup tables.  
Failure signal: dev accuracy ≤ label-linear (≈0.90) or inference cost > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN with shared byte embeddings for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Embedding(256→E) → Conv1D(K filters, kernel=3, pad=1) → ReLU → GlobalAvgPool → Linear(C=2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1.
Weights format (little-endian):
  int32 magic=0x434E4E31, d, K, C, E
  float32 emb[256*E], conv_w[K*E*3], conv_b[K], linear_w[C*K], linear_b[C]"""
import json, math, struct, sys

import numpy as np

E, K = 8, 16          # embedding dim, number of filters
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
    d = card["input"]["bytes"]; C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # --- parameters ---
    emb = (rng.normal(0, 1, (256, E)) * 0.01).astype(np.float32)
    conv_w = (rng.normal(0, 1, (K, E, 3)) * np.sqrt(2.0 / (E * 3))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    linear_w = (rng.normal(0, 1, (C, K)) * np.sqrt(2.0 / K)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)
    params = [emb, conv_w, conv_b, linear_w, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # --- training loop ---
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d) uint8
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            emb_x = emb[xb]                    # (B, d, E)
            pad = np.pad(emb_x, ((0,0),(1,1),(0,0)), mode='constant')  # (B, d+2, E)
            conv_out = np.zeros((B, K, d), np.float32)
            for k in range(K):
                w = conv_w[k]                  # (E, 3)
                conv_out[:, k, :] = (pad[:, :d, :] * w[:, 0]).sum(axis=2) + \
                                    (pad[:, 1:d+1, :] * w[:, 1]).sum(axis=2) + \
                                    (pad[:, 2:d+2, :] * w[:, 2]).sum(axis=2)
            conv_out += conv_b[None, :, None]
            relu = np.maximum(conv_out, 0)
            pooled = relu.mean(axis=2)         # (B, K)
            scores = pooled @ linear_w.T + linear_b  # (B, C)

            # softmax cross-entropy
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            d_scores = (probs / B).astype(np.float32)

            # backward
            d_linear_w = d_scores.T @ pooled
            d_linear_b = d_scores.sum(axis=0)
            d_pooled = d_scores @ linear_w

            d_relu = d_pooled[:, :, None] / d
            d_relu *= (conv_out > 0)

            d_conv_b = d_relu.sum(axis=(0,2))
            d_conv_w = np.zeros_like(conv_w)
            for o in range(3):
                d_conv_w[:, :, o] = np.einsum('bkt,bte->ke', d_relu, pad[:, o:o+d, :])

            d_pad = np.zeros_like(pad)
            for o in range(3):
                d_pad[:, o:o+d, :] += np.einsum('bkt,ke->bte', d_relu, conv_w[:, :, o])
            d_emb_x = d_pad[:, 1:d+1, :]

            d_emb = np.zeros_like(emb)
            np.add.at(d_emb, xb.ravel(), d_emb_x.reshape(-1, E))

            # L2 regularization
            d_emb += L2 * emb
            d_conv_w += L2 * conv_w
            d_linear_w += L2 * linear_w

            grads = [d_emb, d_conv_w, d_conv_b, d_linear_w, d_linear_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # --- write weights ---
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, K, C, E)
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            linear_w.astype("<f4").tobytes() +
            linear_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class (0 or 1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    int d = hd[1], K = hd[2], C = hd[3], E = hd[4];
    if (C != 2 || d != 64 || K <= 0 || E <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 20L + 4L * (256L * E + (long)K * E * 3 + K + (long)C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)K * E * 3;
    const float *linear_w = conv_b + K;
    const float *linear_b = linear_w + (long)C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_x = malloc(sizeof(float) * d * E);
    float *conv_out = malloc(sizeof(float) * K * d);
    float *pooled = malloc(sizeof(float) * K);
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* embedding lookup */
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            memcpy(emb_x + (long)j * E, e, sizeof(float) * E);
        }

        /* conv1d + ReLU */
        for (int f = 0; f < K; f++) {
            const float *w = conv_w + (long)f * E * 3;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int o = 0; o < 3; o++) {
                    int p = t + o - 1;  // padding=1
                    if (p >= 0 && p < d) {
                        const float *inp = emb_x + (long)p * E;
                        for (int c = 0; c < E; c++) sum += inp[c] * w[(long)c * 3 + o];
                    }
                }
                conv_out[(long)f * d + t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        /* global average pooling */
        for (int f = 0; f < K; f++) {
            float acc = 0.0f;
            for (int t = 0; t < d; t++) acc += conv_out[(long)f * d + t];
            pooled[f] = acc / d;
        }

        /* linear */
        scores[0] = linear_b[0]; scores[1] = linear_b[1];
        for (int c = 0; c < C; c++) {
            const float *w = linear_w + (long)c * K;
            for (int f = 0; f < K; f++) scores[c] += pooled[f] * w[f];
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```