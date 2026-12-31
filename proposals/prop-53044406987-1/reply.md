```hypothesis
Family: label-conv1d. Anomalies (spike, level shift, frequency change) are translation-invariant temporal patterns. A 1D convolution after per-position byte embeddings captures these better than the purely position-wise linear model, while staying small (E=8, K=3, C_out=4). If dev accuracy does not exceed label-linear by ≥0.5% or match it at lower CPU cost, the added complexity is not justified.
```

```python
"""label-conv1d: 1D convolution on per-position byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position embedding (64×256×E) -> Conv1d(K, E, C_out, ReLU) -> GlobalMaxPool -> Linear(C_out, 2).
Hyperparameters: E=8, K=3, C_out=4, lr=3e-3, L2=1e-4, batch=64, epochs=100.
Weights format: magic 0x434F4E31, d, E, K, C_out, C; then embeddings[d][256][E], conv_w[K][E][C_out], conv_b[C_out], lin_w[C_out][C], lin_b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

E, K, C_OUT = 8, 3, 4
SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 100
PAD = (K - 1) // 2  # 1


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.normal(0, 0.01, (d, 256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    conv_w = (rng.normal(0, 0.01, (K, E, C_OUT)) * math.sqrt(6.0 / (K * E))).astype(np.float32)
    conv_b = np.zeros(C_OUT, np.float32)
    lin_w = (rng.normal(0, 0.01, (C_OUT, C)) * math.sqrt(6.0 / C_OUT)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(batch_X):
        B = batch_X.shape[0]
        # Embedding lookup: (B, d, E)
        seq = emb[np.arange(d)[None, :, None], batch_X[:, :, None], np.arange(E)[None, None, :]]
        # Conv1d with padding
        seq_pad = np.pad(seq, ((0, 0), (PAD, PAD), (0, 0)), mode='constant')
        conv_out = np.zeros((B, d, C_OUT), np.float32)
        for c in range(C_OUT):
            for k in range(K):
                conv_out[:, :, c] += np.tensordot(seq_pad[:, k:k+d, :], conv_w[k, :, c], axes=([2], [1]))
        conv_out += conv_b
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # Global max pool
        pool = conv_out.max(axis=1)  # (B, C_OUT)
        # Linear
        logits = pool @ lin_w + lin_b  # (B, C)
        return logits, pool, conv_out, seq

    def backward(batch_X, yy, logits, pool, conv_out, seq):
        B = batch_X.shape[0]
        # Softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), yy] -= 1.0
        probs /= B  # (B, C)

        # Linear grad
        d_lin_w = pool.T @ probs + L2 * lin_w
        d_lin_b = probs.sum(axis=0)
        d_pool = probs @ lin_w.T  # (B, C_OUT)

        # Max pool grad
        d_conv_out = np.zeros_like(conv_out)
        for b in range(B):
            for c in range(C_OUT):
                t_max = np.argmax(conv_out[b, :, c])
                d_conv_out[b, t_max, c] = d_pool[b, c]

        # ReLU grad
        d_conv_out[conv_out <= 0] = 0.0

        # Conv grad
        d_conv_w = np.zeros_like(conv_w)
        d_conv_b = d_conv_out.sum(axis=(0, 1))
        seq_pad = np.pad(seq, ((0, 0), (PAD, PAD), (0, 0)), mode='constant')
        for c in range(C_OUT):
            for k in range(K):
                # d_conv_w[k, :, c] = sum_{b,t} seq_pad[b, t+k, :] * d_conv_out[b, t, c]
                d_conv_w[k, :, c] = np.tensordot(seq_pad[:, k:k+d, :], d_conv_out[:, :, c], axes=([0, 1], [0, 1]))
        d_conv_w += L2 * conv_w

        # Embedding grad
        d_seq_pad = np.zeros_like(seq_pad)
        for c in range(C_OUT):
            for k in range(K):
                d_seq_pad[:, k:k+d, :] += np.tensordot(d_conv_out[:, :, c], conv_w[k, :, c], axes=([], [1]))
        d_seq = d_seq_pad[:, PAD:PAD+d, :]  # (B, d, E)

        d_emb = np.zeros_like(emb)
        for b in range(B):
            for j in range(d):
                byte = batch_X[b, j]
                d_emb[j, byte, :] += d_seq[b, j, :]
        d_emb += L2 * emb

        return [d_emb, d_conv_w, d_conv_b, d_lin_w, d_lin_b]

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_X, yy = X[idx], y[idx]
            logits, pool, conv_out, seq = forward(batch_X)
            grads = backward(batch_X, yy, logits, pool, conv_out, seq)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434F4E31  # CON1
    header = struct.pack("<6i", magic, d, E, K, C_OUT, C)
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
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0/1). */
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
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], C_OUT = hd[4], C = hd[5];
    if (d != 64 || C != 2 || K != 3 || E != 8 || C_OUT != 4) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = (K - 1) / 2;
    size_t expected = 24
        + (size_t)d * 256 * E * 4
        + (size_t)K * E * C_OUT * 4
        + (size_t)C_OUT * 4
        + (size_t)C_OUT * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + (size_t)d * 256 * E;
    const float *conv_b = conv_w + (size_t)K * E * C_OUT;
    const float *lin_w = conv_b + C_OUT;
    const float *lin_b = lin_w + (size_t)C_OUT * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *seq = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * C_OUT * sizeof(float));
    float *pool = malloc(C_OUT * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((size_t)j * 256 + xi[j]) * E;
            memcpy(seq + j * E, e, E * sizeof(float));
        }

        // Conv1d with padding
        for (int t = 0; t < d; t++) {
            for (int c = 0; c < C_OUT; c++) {
                float sum = conv_b[c];
                for (int kk = 0; kk < K; kk++) {
                    int tin = t + kk - PAD;
                    if (tin >= 0 && tin < d) {
                        const float *s = seq + tin * E;
                        const float *w = conv_w + (kk * E + 0) * C_OUT + c;
                        for (int e = 0; e < E; e++) sum += s[e] * w[e * C_OUT];
                    }
                }
                conv_out[t * C_OUT + c] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int c = 0; c < C_OUT; c++) {
            float mx = -INFINITY;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * C_OUT + c];
                if (v > mx) mx = v;
            }
            pool[c] = mx;
        }

        // Linear
        scores[0] = lin_b[0];
        scores[1] = lin_b[1];
        for (int c = 0; c < C_OUT; c++) {
            scores[0] += pool[c] * lin_w[c * C + 0];
            scores[1] += pool[c] * lin_w[c * C + 1];
        }

        unsigned char best = (scores[0] > scores[1]) ? 0 : 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```