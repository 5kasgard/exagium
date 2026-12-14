```hypothesis
We propose label-cnn: a character-level CNN with embeddings (dim 32), one 1D convolutional layer (kernel 3, 64 filters, ReLU), global max pooling, and a linear classifier (65 classes). This architecture captures local n-gram features hierarchically and learns distributed representations, which should surpass interpolated Kneser-Ney (0.5157) by modeling nonlinear combinations. If dev accuracy remains below 0.5157, the model capacity or training regime is insufficient.
```

```python
"""label-cnn: character-level CNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: embedding(256,32) -> conv1d(kernel=3, filters=64, ReLU) -> global max pool -> linear(65).
Adam lr=1e-3, batch=64, epochs=20, L2=1e-5.
Weights format: magic 0x434E4E31, d, E, C1, K, C; then float32 arrays:
emb[256*E], conv_w[C1*E*K], conv_b[C1], lin_w[C*C1], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 20
E = 32          # embedding dim
C1 = 64         # conv filters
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (E * K)), (C1, E, K))).astype(np.float32)
    conv_b = np.zeros(C1, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / C1), (C, C1))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # precompute embedding lookup indices for speed
    # we'll do embedding lookup per batch

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = xb.shape[0]

            # forward
            # embedding: (b, d, E)
            x_emb = emb[xb]      # (b, d, E)
            # conv1d valid: output length L = d - K + 1 = 14
            L = d - K + 1
            conv_out = np.zeros((b, L, C1), np.float32)
            for f in range(C1):
                for p in range(L):
                    # x_emb[:, p:p+K, :] shape (b, K, E)
                    # conv_w[f] shape (E, K) -> need (K, E) for dot
                    # compute dot over last two dims: sum_{k,e} x_emb[:,p+k,e] * conv_w[f,e,k]
                    # we can do: (x_emb[:, p:p+K] * conv_w[f].T).sum(axis=(1,2))
                    # but let's do explicit loops for clarity (b small)
                    # Actually vectorize over batch:
                    window = x_emb[:, p:p+K]                 # (b, K, E)
                    w = conv_w[f].transpose(1, 0)            # (K, E)
                    # batched matrix multiplication: (b, K, E) @ (K, E)^T -> (b, K, K)? No.
                    # We want sum_{k,e} window[b,k,e] * w[k,e] -> (b,)
                    conv_out[:, p, f] = np.einsum('bke,ke->b', window, w)
                conv_out[:, :, f] += conv_b[f]
            # ReLU
            np.maximum(conv_out, 0, out=conv_out)
            # global max pool over L
            pooled = conv_out.max(axis=1)                    # (b, C1)
            # linear
            logits = pooled @ lin_w.T + lin_b                # (b, C)
            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # loss gradient
            grad_logits = probs.copy()
            grad_logits[np.arange(b), yb] -= 1.0
            grad_logits /= b

            # backward
            # linear
            grad_lin_w = grad_logits.T @ pooled + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ lin_w                # (b, C1)

            # max pool backward: route gradient to max positions
            grad_conv = np.zeros_like(conv_out)
            for i in range(b):
                for f in range(C1):
                    max_pos = np.argmax(conv_out[i, :, f])
                    grad_conv[i, max_pos, f] = grad_pooled[i, f]

            # ReLU backward
            grad_conv[conv_out <= 0] = 0.0

            # conv backward
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0,1))
            grad_x_emb = np.zeros_like(x_emb)
            for f in range(C1):
                w = conv_w[f].transpose(1, 0)   # (K, E)
                for p in range(L):
                    # grad_conv[:, p, f] shape (b,)
                    g = grad_conv[:, p, f][:, None, None]   # (b,1,1)
                    window = x_emb[:, p:p+K]                # (b, K, E)
                    # grad_conv_w[f] += sum_b g * window
                    grad_conv_w[f] += np.einsum('b,bke->ke', grad_conv[:, p, f], window)
                    # grad_x_emb[:, p:p+K] += g * w
                    grad_x_emb[:, p:p+K] += g * w[None, :, :]

            # embedding backward: scatter add
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb, grad_x_emb)
            grad_emb += L2 * emb

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, E, C1, K, C)
    out = header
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
/* label-cnn inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index).
 * Weights format: magic 0x434E4E31, d, E, C1, K, C (int32 each).
 * Then float32 arrays: emb[256*E], conv_w[C1*E*K], conv_b[C1], lin_w[C*C1], lin_b[C]. */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C1 = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E != 32 || C1 != 64 || K != 3) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 24 + 4L * (256L*E + C1*E*K + C1 + C*C1 + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + C1 * E * K;
    const float *lin_w = conv_b + C1;
    const float *lin_b = lin_w + C * C1;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc((d - K + 1) * C1 * sizeof(float));
    float *pooled = malloc(C1 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int p = 0; p < d; p++) {
            const float *e = emb + xi[p] * E;
            memcpy(x_emb + p * E, e, E * sizeof(float));
        }

        // conv1d valid + ReLU
        int L = d - K + 1;
        for (int f = 0; f < C1; f++) {
            const float *w = conv_w + f * E * K;
            for (int p = 0; p < L; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *xp = x_emb + (p + kk) * E;
                    const float *wk = w + kk * E;
                    for (int e = 0; e < E; e++) sum += xp[e] * wk[e];
                }
                conv_out[p * C1 + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < C1; f++) {
            float mx = conv_out[f];
            for (int p = 1; p < L; p++) {
                float v = conv_out[p * C1 + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            const float *w = lin_w + c * C1;
            for (int f = 0; f < C1; f++) sum += pooled[f] * w[f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```