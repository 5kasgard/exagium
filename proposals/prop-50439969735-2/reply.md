```hypothesis
Family: label-cnn1d. A tiny 1D CNN with byte embeddings (E=8), 16 filters of kernel 3, global average pooling, and a linear head. The temporal structure of sinusoids and anomalies (spikes, level shifts, frequency changes) is captured by local convolutional filters, which a linear per-byte model cannot. If dev accuracy does not exceed label-linear by at least 1%, the added complexity is not justified.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
E = 8        # embedding dimension
F = 16       # number of filters
K = 3        # kernel size
C = 2        # classes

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

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    T = d - K + 1  # convolution output length

    def forward(X_batch):
        B = X_batch.shape[0]
        emb_seq = emb[X_batch]  # (B, d, E)
        conv_out = np.zeros((B, T, F), dtype=np.float32)
        for k in range(K):
            conv_out += emb_seq[:, k:k+T, :] @ conv_w[:, :, k].T  # (B, T, E) @ (E, F)
        conv_out += conv_b
        np.maximum(conv_out, 0, out=conv_out)
        pooled = conv_out.mean(axis=1)  # (B, F)
        logits = pooled @ lin_w + lin_b  # (B, C)
        return logits, pooled, conv_out, emb_seq

    def loss_grad(logits, y_batch):
        B = logits.shape[0]
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            logits, pooled, conv_out, emb_seq = forward(X_batch)
            g_logits = loss_grad(logits, y_batch)

            # Linear gradients
            g_lin_w = pooled.T @ g_logits
            g_lin_b = g_logits.sum(axis=0)

            # Pooled gradients
            g_pooled = g_logits @ lin_w.T  # (B, F)

            # Conv_out gradients (before pooling)
            g_conv_out = g_pooled[:, None, :] / T  # (B, 1, F) -> broadcast to (B, T, F)
            g_conv_out *= (conv_out > 0)  # ReLU gradient

            # Conv weight gradients
            g_conv_w = np.zeros_like(conv_w)
            for k in range(K):
                emb_slice = emb_seq[:, k:k+T, :]  # (B, T, E)
                g_conv_w[:, :, k] = (emb_slice.transpose(2,0,1) @ g_conv_out).T  # (F, E)

            g_conv_b = g_conv_out.sum(axis=(0,1))

            # Embedding sequence gradients
            g_emb_seq = np.zeros_like(emb_seq)
            for f in range(F):
                for k in range(K):
                    g_emb_seq[:, k:k+T, :] += g_conv_out[:, :, f:f+1] * conv_w[f, :, k]

            # Embedding gradients (scatter add)
            g_emb = np.zeros_like(emb)
            g_emb_flat = g_emb_seq.reshape(-1, E)
            X_flat = X_batch.ravel()
            np.add.at(g_emb, X_flat, g_emb_flat)

            # L2 regularization
            g_emb += L2 * emb
            g_conv_w += L2 * conv_w
            g_lin_w += L2 * lin_w

            grads = [g_emb, g_conv_w, g_conv_b, g_lin_w, g_lin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x434E4E31  # 'CNN1' as little-endian int32
    out = struct.pack("<6i", magic, d, E, F, K, C)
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
/* label-cnn1d inference: ./infer weights.bin in.rec N */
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
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights config\n"); return 3; }
    int T = d - K + 1;
    long expected = 24
        + 4L * 256 * E
        + 4L * F * E * K
        + 4L * F
        + 4L * F * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + F * E * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_seq = malloc(sizeof(float) * d * E);
    float *conv_out = malloc(sizeof(float) * T * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *src = emb + xi[t] * E;
            float *dst = emb_seq + t * E;
            for (int e = 0; e < E; e++) dst[e] = src[e];
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * E * K;
            float b = conv_b[f];
            for (int t = 0; t < T; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    const float *e = emb_seq + (t + kk) * E;
                    const float *ww = w + kk * E;
                    for (int e_idx = 0; e_idx < E; e_idx++) sum += e[e_idx] * ww[e_idx];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < T; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / T;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_seq); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```