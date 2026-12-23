```hypothesis
Family: label-cnn1d (1D convolution on byte embeddings).  
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a small 1D CNN with byte embeddings captures shift-invariant features better than per-byte linear models while staying lightweight.  
Failure: If dev accuracy does not exceed label-linear by ≥0.5% or inference cost exceeds 2× label-linear.
```
```python
"""label-cnn1d: 1D CNN on byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: embed(256→8) → conv1d(16 filters, kernel=3, valid) → ReLU → global avg pool → linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=50.
Weights format: magic 0x434E4E31, embed_dim, num_filters, kernel_size, num_classes;
float32 arrays in order: E[256*embed_dim], W[num_filters*embed_dim*kernel_size],
b[num_filters], V[num_filters*num_classes], c[num_classes]."""
import json, math, struct, sys

import numpy as np

SEED = 1
EMBED_DIM = 8
NUM_FILTERS = 16
KERNEL_SIZE = 3
BATCH = 64
LR = 3e-3
L2 = 1e-4
EPOCHS = 50
MAGIC = 0x434E4E31  # 'CNN1'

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
    E = (rng.normal(0, 0.01, (256, EMBED_DIM))).astype(np.float32)
    W = (rng.normal(0, math.sqrt(2.0 / (EMBED_DIM * KERNEL_SIZE)), (NUM_FILTERS, EMBED_DIM, KERNEL_SIZE))).astype(np.float32)
    b = np.zeros(NUM_FILTERS, np.float32)
    V = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C))).astype(np.float32)
    c = np.zeros(C, np.float32)
    params = [E, W, b, V, c]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute sliding window indices for valid convolution
    win_len = d - KERNEL_SIZE + 1  # 62

    def forward(X_batch):
        # X_batch: (m, d) uint8
        m = X_batch.shape[0]
        # Embed: (m, d, embed_dim)
        emb = E[X_batch]  # (m, d, embed_dim)
        # Conv1d valid: (m, win_len, num_filters)
        conv_out = np.zeros((m, win_len, NUM_FILTERS), np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, :, f] += emb[:, k:k+win_len, :] @ W[f, :, k].T
        conv_out += b
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global average pool: (m, num_filters)
        pooled = conv_out.mean(axis=1)
        # Linear
        logits = pooled @ V + c
        return logits, pooled, conv_out, emb

    def loss_grad(logits, y_batch):
        m = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(m), y_batch] -= 1.0
        probs /= m
        return probs.astype(np.float32)

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, pooled, conv_out, emb = forward(Xb)
            g_logits = loss_grad(logits, yb)  # (m, C)

            # Gradients
            g_V = pooled.T @ g_logits + L2 * V
            g_c = g_logits.sum(axis=0)
            g_pooled = g_logits @ V.T  # (m, num_filters)

            # Backprop through pooling
            g_conv = g_pooled[:, None, :] / win_len  # (m, 1, num_filters)
            # ReLU mask
            g_conv *= (conv_out > 0).astype(np.float32)

            # Backprop through conv
            g_W = np.zeros_like(W)
            g_b = g_conv.sum(axis=(0,1))
            g_emb = np.zeros_like(emb)
            for f in range(NUM_FILTERS):
                g_b[f] = g_conv[:, :, f].sum()
                for k in range(KERNEL_SIZE):
                    g_W[f, :, k] = emb[:, k:k+win_len, :].transpose(0,2,1) @ g_conv[:, :, f]
                    g_emb[:, k:k+win_len, :] += g_conv[:, :, f][:, :, None] * W[f, :, k]

            # Backprop through embedding
            g_E = np.zeros_like(E)
            np.add.at(g_E, Xb, g_emb)

            grads = [g_E, g_W, g_b, g_V, g_c]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    out = struct.pack("<5i", MAGIC, EMBED_DIM, NUM_FILTERS, KERNEL_SIZE, C)
    out += E.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += c.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int embed_dim = hd[1], num_filters = hd[2], kernel_size = hd[3], C = hd[4];
    int d = 64;  // fixed by task
    int win_len = d - kernel_size + 1;
    long expected = 20L
        + 256L * embed_dim
        + (long)num_filters * embed_dim * kernel_size
        + num_filters
        + (long)num_filters * C
        + C;
    if (nw != 4L * expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += 256 * embed_dim;
    const float *W = p; p += (long)num_filters * embed_dim * kernel_size;
    const float *b = p; p += num_filters;
    const float *V = p; p += (long)num_filters * C;
    const float *c = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc((size_t)d * embed_dim * sizeof(float));
    float *conv_out = malloc((size_t)win_len * num_filters * sizeof(float));
    float *pooled = malloc((size_t)num_filters * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embed
        for (int j = 0; j < d; j++) {
            const float *e = E + xi[j] * embed_dim;
            memcpy(emb + j * embed_dim, e, embed_dim * sizeof(float));
        }

        // Conv1d valid + ReLU
        for (int f = 0; f < num_filters; f++) {
            const float *Wf = W + f * embed_dim * kernel_size;
            for (int t = 0; t < win_len; t++) {
                float acc = b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    const float *emb_t = emb + (t + kk) * embed_dim;
                    const float *Wfk = Wf + kk * embed_dim;
                    for (int ed = 0; ed < embed_dim; ed++) {
                        acc += emb_t[ed] * Wfk[ed];
                    }
                }
                conv_out[t * num_filters + f] = acc > 0 ? acc : 0;
            }
        }

        // Global average pool
        for (int f = 0; f < num_filters; f++) {
            float sum = 0;
            for (int t = 0; t < win_len; t++) sum += conv_out[t * num_filters + f];
            pooled[f] = sum / win_len;
        }

        // Linear
        for (int cl = 0; cl < C; cl++) {
            float acc = c[cl];
            for (int f = 0; f < num_filters; f++) acc += pooled[f] * V[f * C + cl];
            logits[cl] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```