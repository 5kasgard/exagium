```hypothesis
Family: label-cnn1d (1D CNN with shared embeddings and global max pooling).  
Why: Character-level language modeling benefits from local n-gram features; a CNN captures these with weight sharing across positions, fewer parameters than a full MLP, and strong inductive bias for sequences. The 16-byte context is ideal for kernel sizes 3-5. Global max pooling yields a fixed-size representation for the final linear layer.  
Failure signal: If dev accuracy remains below 0.45, the model lacks capacity or the optimization is insufficient to beat Kneser-Ney's 0.5157.
```

```python
"""label-cnn1d: 1D CNN with shared embeddings, global max pooling, and a linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only.
Weights format (little-endian):
  int32 magic=0x434E4E31 ('CNN1'), d=16, E=32, F=64, K=3, C=65
  float32 emb[256*E]
  float32 conv_w[F*E*K], conv_b[F]
  float32 fc_w[F*C], fc_b[C]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

E = 32          # embedding dimension
F = 64          # number of filters
K = 3           # kernel size
assert K <= 16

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
    C = card["classes"]
    d = X.shape[1]
    assert d == 16
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        # X_batch: (B, d) uint8
        B = X_batch.shape[0]
        # Embedding lookup: (B, d, E)
        x_emb = emb[X_batch]  # (B, d, E)
        # Conv1d: (B, d-K+1, F)
        conv_out = np.zeros((B, d - K + 1, F), dtype=np.float32)
        for i in range(d - K + 1):
            # x_emb[:, i:i+K, :] -> (B, K, E)
            # conv_w -> (F, E, K) -> transpose to (K, E, F)
            # We want sum_{k,e} x_emb[:, i+k, e] * conv_w[f, e, k]
            # Using tensordot: (B, K, E) @ (K, E, F) -> (B, F)
            conv_out[:, i, :] = np.tensordot(x_emb[:, i:i+K, :], conv_w.transpose(2, 1, 0), axes=([1,2],[0,1]))
        conv_out += conv_b
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # Global max pooling over time: (B, F)
        pooled = conv_out.max(axis=1)
        # Linear: (B, C)
        logits = pooled @ fc_w + fc_b
        return logits, pooled, conv_out, x_emb

    def softmax_cross_entropy_grad(logits, y_batch):
        # logits: (B, C), y_batch: (B,)
        B = logits.shape[0]
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B  # gradient w.r.t logits

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            logits, pooled, conv_out, x_emb = forward(X_batch)
            g_logits = softmax_cross_entropy_grad(logits, y_batch)  # (B, C)

            # Gradients for fc
            g_fc_w = pooled.T @ g_logits + L2 * fc_w  # (F, C)
            g_fc_b = g_logits.sum(axis=0)             # (C,)

            # Gradient for pooled: (B, F)
            g_pooled = g_logits @ fc_w.T

            # Gradient for conv_out: (B, d-K+1, F)
            g_conv_out = np.zeros_like(conv_out)
            # Max pooling gradient: only the max position gets the gradient
            max_pos = conv_out.argmax(axis=1)  # (B, F)
            for b in range(B):
                for f in range(F):
                    g_conv_out[b, max_pos[b, f], f] = g_pooled[b, f]
            # ReLU gradient
            g_conv_out[conv_out <= 0] = 0.0

            # Gradient for conv_w and conv_b
            g_conv_w = np.zeros_like(conv_w)  # (F, E, K)
            g_conv_b = g_conv_out.sum(axis=(0,1))  # (F,)
            # For each position i, we have x_emb[:, i:i+K, :] (B, K, E) and g_conv_out[:, i, :] (B, F)
            # We want to accumulate: for each f,e,k: sum_b x_emb[b, i+k, e] * g_conv_out[b, i, f]
            # This is equivalent to: for each i, tensordot(x_emb[:, i:i+K, :], g_conv_out[:, i, :], axes=(0,0)) -> (K, E, F)
            for i in range(d - K + 1):
                # (B, K, E) and (B, F) -> (K, E, F)
                g = np.tensordot(x_emb[:, i:i+K, :], g_conv_out[:, i, :], axes=(0,0))
                g_conv_w += g.transpose(2, 1, 0)  # (F, E, K)

            g_conv_w += L2 * conv_w

            # Gradient for embeddings: (256, E)
            g_emb = np.zeros_like(emb)
            # x_emb = emb[X_batch] -> (B, d, E)
            # g_x_emb = sum over conv positions of g_conv_out contribution
            # For each position i, each filter f, each k, we have g_conv_out[b, i, f] * conv_w[f, :, k] added to x_emb[b, i+k, :]
            # We can compute g_x_emb by iterating over i and k:
            g_x_emb = np.zeros_like(x_emb)  # (B, d, E)
            for i in range(d - K + 1):
                for k in range(K):
                    # g_conv_out[:, i, :] (B, F) @ conv_w[:, :, k].T (F, E) -> (B, E)
                    g_x_emb[:, i+k, :] += g_conv_out[:, i, :] @ conv_w[:, :, k]
            # Scatter-add to g_emb
            np.add.at(g_emb, X_batch, g_x_emb)
            g_emb += L2 * emb

            grads = [g_emb, g_conv_w, g_conv_b, g_fc_w, g_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # header: magic, d, E, F, K, C (6 int32)
    header = struct.pack("<6i", 0x434E4E31, d, E, F, K, C)
    # flatten in order: emb, conv_w, conv_b, fc_w, fc_b
    out = header
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index 0..64).
 * Weights format: see train.py. */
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
    if (d != 16 || E != 32 || F != 64 || K != 3 || C != 65) {
        fprintf(stderr, "unexpected hyperparameters\n"); return 3;
    }
    // Expected weight size: header(24) + emb(256*E) + conv_w(F*E*K) + conv_b(F) + fc_w(F*C) + fc_b(C)
    long expected = 24 + 4L * (256L*E + F*E*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + F * E * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *x_emb = malloc(d * E * sizeof(float));          // 16*32
    float *conv_out = malloc((d - K + 1) * F * sizeof(float)); // 14*64
    float *pooled = malloc(F * sizeof(float));             // 64
    float *logits = malloc(C * sizeof(float));             // 65

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }

        // Conv1d + ReLU
        for (int t = 0; t < d - K + 1; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = conv_w + (f * E + 0) * K + kk; // stride: F x (E x K)
                    const float *x_ptr = x_emb + (t + kk) * E;
                    for (int e = 0; e < E; e++) {
                        sum += x_ptr[e] * w[e * K];
                    }
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f];
            for (int t = 1; t < d - K + 1; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```