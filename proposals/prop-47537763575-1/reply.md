```hypothesis
Family: label-cnn1d — a 1-D convolutional network with shared embeddings across the 16-byte context.
Why: Character-level language modeling benefits from local n-gram features (captured by convolutions) and weight sharing across positions (unlike position-dependent tables in label-linear/mlp). A tiny CNN (embedding 32, 64 filters, kernel 3) has ~12k parameters, trains in seconds, and runs fast in C with no BLAS.
Failure signal: If dev accuracy ≤ 0.5157 (label-kn) or inference cost exceeds label-linear by >2×, the architecture is not a good fit for this context length.
```

```python
"""label-cnn1d: 1-D CNN with shared embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: Embedding(256, E) -> Conv1d(E, F, K=3, padding=1) -> ReLU -> GlobalAvgPool -> Dense(F, C=65).
Exported as float32 little-endian: magic 0x434E4E31, d, E, F, K, C; then embedding, conv_w, conv_b, dense_w, dense_b."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
E, F, K = 32, 64, 3          # embedding dim, filters, kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 128, 600000, 50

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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)   # 0..64
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, E, K)) * math.sqrt(6.0 / (E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    dense_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)
    params = [emb, conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Helpers
    def forward(x_batch):   # x_batch: (B, d) uint8
        B = x_batch.shape[0]
        # Embedding lookup: (B, d, E)
        x_emb = emb[x_batch]
        # Conv1d with padding=1: output (B, d, F)
        conv_out = np.zeros((B, d, F), np.float32)
        for i in range(d):
            # indices i-1, i, i+1 with zero padding
            for k in range(K):
                idx = i + k - 1
                if 0 <= idx < d:
                    # (B, E) @ (E, F) -> (B, F)
                    conv_out[:, i, :] += x_emb[:, idx, :] @ conv_w[:, :, k].T
        conv_out += conv_b
        np.maximum(conv_out, 0, out=conv_out)          # ReLU
        # Global average pooling over d positions: (B, F)
        pooled = conv_out.mean(axis=1)
        # Dense: (B, C)
        logits = pooled @ dense_w.T + dense_b
        return logits, pooled, conv_out, x_emb

    def softmax_grad(logits, y_idx):
        # logits (B, C), y_idx (B,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs.astype(np.float32) / len(y_idx)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, conv_out, x_emb = forward(xb)
            g_logits = softmax_grad(logits, yb)                     # (B, C)
            # Dense grads
            g_dense_w = g_logits.T @ pooled + L2 * dense_w           # (C, F)
            g_dense_b = g_logits.sum(axis=0)                         # (C,)
            # Pooled grad
            g_pooled = g_logits @ dense_w                            # (B, F)
            # Conv_out grad (after pooling and ReLU)
            g_conv_out = np.repeat(g_pooled[:, None, :] / d, d, axis=1)   # (B, d, F)
            g_conv_out[conv_out == 0] = 0.0                          # ReLU backprop
            # Conv grads
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = g_conv_out.sum(axis=(0, 1))
            g_x_emb = np.zeros_like(x_emb)
            for i in range(d):
                for k in range(K):
                    idx_k = i + k - 1
                    if 0 <= idx_k < d:
                        # g_conv_w[:, :, k] += g_conv_out[:, i, :].T @ x_emb[:, idx_k, :]
                        g_conv_w[:, :, k] += g_conv_out[:, i, :].T @ x_emb[:, idx_k, :]
                        g_x_emb[:, idx_k, :] += g_conv_out[:, i, :] @ conv_w[:, :, k]
            g_conv_w += L2 * conv_w
            # Embedding grads: scatter-add g_x_emb into g_emb
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, xb.ravel(), g_x_emb.reshape(-1, E))
            g_emb += L2 * emb
            grads = [g_emb, g_conv_w, g_conv_b, g_dense_w, g_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<6i", magic, d, E, F, K, C)
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            dense_w.astype("<f4").tobytes() +
            dense_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d=16, E, F, K=3, C=65
 *   float32 emb[256][E]
 *   float32 conv_w[F][E][K]
 *   float32 conv_b[F]
 *   float32 dense_w[C][F]
 *   float32 dense_b[C] */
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
    if (d != 16 || K != 3 || C != 65 || E <= 0 || F <= 0) { fprintf(stderr, "bad hyperparams\n"); return 3; }
    long expected = 24L + 4L * (256L * E + (long)F * E * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb   = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pooled   = malloc(sizeof(float) * F);
    float *logits   = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Embedding lookup + Conv1d (padding=1) */
        for (int p = 0; p < d; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - 1;
                    if (idx < 0 || idx >= d) continue;
                    const float *e = emb + (long)xi[idx] * E;
                    const float *w = conv_w + ((long)f * E + 0) * K + kk;
                    for (int e_idx = 0; e_idx < E; e_idx++)
                        sum += e[e_idx] * w[e_idx * K];
                }
                conv_out[p * F + f] = sum > 0.0f ? sum : 0.0f;   // ReLU
            }
        }

        /* Global average pooling */
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) sum += conv_out[p * F + f];
            pooled[f] = sum / d;
        }

        /* Dense layer */
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * dense_w[(long)c * F + f];
            logits[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```