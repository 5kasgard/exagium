```hypothesis
Family: label-cnn1d – a tiny 1D convolutional network over learned character embeddings.
Why: 16-byte context is a short sequence; a width-3 convolution with ReLU and global max-pooling captures local n-gram patterns (like a neural n-gram) while sharing parameters across positions, giving stronger generalization than fixed-order n-grams. The model stays tiny (~5k params) so inference is a few microseconds.
Failure signal: dev accuracy ≤ 0.5157 (label-kn) or inference > 5 µs/item.
```

```python
"""label-cnn1d: 1D CNN over character embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: embed(256→E) → conv1d(K=3, E→F, padding=1) → ReLU → global max pool → linear(F→C) → softmax.
Train: Adam, lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Weights format (little-endian):
  uint32 magic=0x434E4E31 ('CNN1'), int32 d=16, E, F, K=3, C=65
  float32 emb[256*E], conv_w[K*E*F], conv_b[F], lin_w[F*C], lin_b[C]"""
import json, math, struct, sys

import numpy as np

E = 8          # embedding dim
F = 32         # conv filters
K = 3          # kernel size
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # params
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (K, E, F)) * math.sqrt(6.0 / (K * E))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(batch_x):
        """batch_x: (B, d) uint8 -> returns logits (B, C), and cache for backward"""
        B = batch_x.shape[0]
        # embedding lookup
        x_emb = emb[batch_x]                     # (B, d, E)
        # padding for same conv
        pad = K // 2
        x_pad = np.pad(x_emb, ((0,0),(pad,pad),(0,0)), mode='constant')  # (B, d+2, E)
        # conv
        conv_out = np.zeros((B, d, F), np.float32)
        for i in range(d):
            window = x_pad[:, i:i+K, :]          # (B, K, E)
            conv_out[:, i, :] = np.einsum('bke,kef->bf', window, conv_w) + conv_b
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # global max pool over positions
        pooled = relu_out.max(axis=1)            # (B, F)
        # linear
        logits = pooled @ lin_w + lin_b          # (B, C)
        cache = (x_emb, x_pad, conv_out, relu_out, pooled)
        return logits, cache

    def loss_and_grad(batch_x, batch_y):
        logits, cache = forward(batch_x)
        x_emb, x_pad, conv_out, relu_out, pooled = cache
        B = batch_x.shape[0]
        # softmax + cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), batch_y] -= 1.0
        probs /= B
        loss = -np.log(np.maximum(probs[np.arange(B), batch_y] + 1.0/B, 1e-12)).mean()
        # backward
        d_lin_w = pooled.T @ probs + L2 * lin_w
        d_lin_b = probs.sum(axis=0)
        d_pooled = probs @ lin_w.T                # (B, F)
        # max pool backward
        d_relu = np.zeros_like(relu_out)
        max_pos = np.argmax(relu_out, axis=1)     # (B, F)
        for b in range(B):
            for f in range(F):
                d_relu[b, max_pos[b, f], f] = d_pooled[b, f]
        # ReLU backward
        d_conv = d_relu * (conv_out > 0)
        # conv backward
        d_conv_w = np.zeros_like(conv_w)
        d_conv_b = d_conv.sum(axis=(0,1))
        d_x_pad = np.zeros_like(x_pad)
        for i in range(d):
            window = x_pad[:, i:i+K, :]           # (B, K, E)
            d_conv_w += np.einsum('bke,bf->kef', window, d_conv[:, i, :])
            d_x_pad[:, i:i+K, :] += np.einsum('bf,kef->bke', d_conv[:, i, :], conv_w)
        # remove padding
        d_x_emb = d_x_pad[:, pad:pad+d, :]
        # embedding backward
        d_emb = np.zeros_like(emb)
        np.add.at(d_emb, batch_x.reshape(-1), d_x_emb.reshape(-1, E))
        d_emb += L2 * emb
        grads = [d_emb, d_conv_w, d_conv_b, d_lin_w, d_lin_b]
        return loss, grads

    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            loss, grads = loss_and_grad(X[idx], y[idx])
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, E, F, K, C)
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || K != 3 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24 + 4L * (256L * E + K * E * F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + K * E * F;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* embedding lookup */
        for (int p = 0; p < d; p++) {
            const float *e = emb + xi[p] * E;
            memcpy(x_emb + p * E, e, E * sizeof(float));
        }

        /* conv1d with padding=1 (K=3) */
        int pad = 1;
        for (int p = 0; p < d; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int src = p + kk - pad;
                    if (src >= 0 && src < d) {
                        const float *w = conv_w + (kk * E + 0) * F + f;
                        const float *xe = x_emb + src * E;
                        for (int e = 0; e < E; e++) sum += xe[e] * w[e * F];
                    }
                }
                conv_out[p * F + f] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        /* global max pool */
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int p = 0; p < d; p++) {
                float v = conv_out[p * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        /* linear */
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```