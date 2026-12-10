```hypothesis
We propose a shared-embedding MLP (label-shared-embedding) that learns a single embedding per byte value (0-255) shared across all 16 context positions, followed by a ReLU hidden layer and a linear output. This reduces parameters vs. position-specific one-hot models and allows generalization across positions, which is crucial for character-level language modeling where the same character has similar meaning regardless of position. It should beat Kneser-Ney by capturing longer-range dependencies and nonlinear interactions. If dev accuracy does not exceed 0.5157, the hypothesis fails.
```

```python
"""Shared-embedding MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: 256 shared embeddings (dim=32) for each byte value -> concatenate 16 positions -> ReLU hidden (128) -> linear output (65).
Adam lr=3e-3, L2=1e-4, batch=64, epochs up to 100 or 600k samples.
Weights format: magic 0x454D4245, d=16, emb_dim, hidden, C; float32 embeddings[256][emb_dim], W1[16*emb_dim][hidden], b1[hidden], W2[hidden][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
EMB_DIM = 32
HIDDEN = 128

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
    d = card["input"]["bytes"]  # 16
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embeddings: 256 x EMB_DIM
    emb = (rng.normal(0, 1, (256, EMB_DIM)) * math.sqrt(1.0 / 256)).astype(np.float32)
    # W1: (d*EMB_DIM) x HIDDEN
    W1 = (rng.normal(0, 1, (d * EMB_DIM, HIDDEN)) * math.sqrt(2.0 / (d * EMB_DIM))).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    # W2: HIDDEN x C
    W2 = (rng.normal(0, 1, (HIDDEN, C)) * math.sqrt(2.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state: m, v for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]  # (B, d)
            yb = y[idx]  # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, EMB_DIM)
            x_emb = emb[xb]  # (B, d, EMB_DIM)
            x_flat = x_emb.reshape(B, d * EMB_DIM)  # (B, d*EMB_DIM)
            h_pre = x_flat @ W1 + b1  # (B, HIDDEN)
            h = np.maximum(h_pre, 0)  # ReLU
            logits = h @ W2 + b2  # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)  # (B, C)

            # Backprop
            grad_W2 = h.T @ grad_logits + L2 * W2  # (HIDDEN, C)
            grad_b2 = grad_logits.sum(axis=0)       # (C,)
            grad_h = grad_logits @ W2.T              # (B, HIDDEN)
            grad_h_pre = grad_h * (h_pre > 0)        # ReLU grad
            grad_W1 = x_flat.T @ grad_h_pre + L2 * W1  # (d*EMB_DIM, HIDDEN)
            grad_b1 = grad_h_pre.sum(axis=0)           # (HIDDEN,)
            # Embedding gradients: scatter-add
            grad_emb = np.zeros_like(emb)
            # For each position j, we need to add grad_h_pre[:, j*EMB_DIM:(j+1)*EMB_DIM] to grad_emb[xb[:, j]]
            # We can do a loop over positions (d=16) and use np.add.at
            for j in range(d):
                bytes_j = xb[:, j]  # (B,)
                grads_j = grad_h_pre[:, j*EMB_DIM:(j+1)*EMB_DIM]  # (B, EMB_DIM)
                np.add.at(grad_emb, bytes_j, grads_j)
            grad_emb += L2 * emb  # L2 on embeddings

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            beta1, beta2 = 0.9, 0.999
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x454D4245  # 'EMBE'
    header = struct.pack("<5i", magic, d, EMB_DIM, HIDDEN, C)
    # All arrays as little-endian float32
    out = header
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Shared-embedding MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x454D4245, d, emb_dim, hidden, C;
 * float32 embeddings[256][emb_dim], W1[d*emb_dim][hidden], b1[hidden], W2[hidden][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D4245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], emb_dim = hd[2], hidden = hd[3], C = hd[4];
    if (d != 16 || C != 65 || emb_dim <= 0 || hidden <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected weight size
    long expected = 20
        + 256L * emb_dim * 4
        + (long)d * emb_dim * hidden * 4
        + hidden * 4
        + (long)hidden * C * 4
        + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + 256L * emb_dim;
    const float *b1 = W1 + (long)d * emb_dim * hidden;
    const float *W2 = b1 + hidden;
    const float *b2 = W2 + (long)hidden * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *h_acc = (float *)malloc(hidden * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Initialize hidden accumulator with bias
        for (int h = 0; h < hidden; h++) h_acc[h] = b1[h];

        // Embedding lookup and accumulate into hidden pre-activation
        for (int j = 0; j < d; j++) {
            unsigned char byte = xi[j];
            const float *e = emb + (long)byte * emb_dim;
            const float *w1_col = W1 + (long)j * emb_dim * hidden;
            for (int h = 0; h < hidden; h++) {
                float sum = 0.0f;
                for (int e_idx = 0; e_idx < emb_dim; e_idx++) {
                    sum += e[e_idx] * w1_col[(long)e_idx * hidden + h];
                }
                h_acc[h] += sum;
            }
        }

        // ReLU
        for (int h = 0; h < hidden; h++) if (h_acc[h] < 0.0f) h_acc[h] = 0.0f;

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < hidden; h++) {
                sum += h_acc[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h_acc);
    free(logits);
    return 0;
}
```