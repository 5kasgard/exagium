```hypothesis
Family: label-concat-mlp (concatenated per-position embeddings + 2-layer MLP).
Why: The existing table families sum per-position embeddings, losing positional interactions. Concatenating embeddings preserves order and allows the hidden layer to learn pairwise/triplet features critical for character-level language modeling. A hidden size of 128 with embedding size 32 gives ~205K parameters (similar to label-linear) but with richer representations. Expect >0.35 accuracy on dev.
Failure: If dev accuracy ≤0.3375 (label-linear), concatenation doesn't help or optimization fails.
```
```python
"""label-concat-mlp: concatenated per-position embeddings + ReLU hidden layer + linear output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x434F4E43, int32 d,D,H,C; float32 embeddings[d*256*D], W1[(d*D)*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
D = 32          # embedding size per position
H = 128         # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 50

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
    # Load data
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split for tuning (last 20%) - not used for final training but kept for reproducibility
    split = int(0.8 * n)
    # We'll train on all data as per contract (after choosing settings on tuning split).
    # Here we just use all data.

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embeddings: d * 256 * D
    emb = (rng.normal(0, 0.01, (d, 256, D)).astype(np.float32))
    # W1: (d*D) x H
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * D)), (d * D, H)).astype(np.float32))
    b1 = np.zeros(H, np.float32)
    # W2: H x C
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32))
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute embedding indices for speed
    # We'll gather embeddings by indexing: emb[j, X[:, j], :] -> (n, D)
    # Then concatenate along axis=1 -> (n, d*D)
    def forward(X_batch):
        # X_batch: (b, d) uint8
        b = X_batch.shape[0]
        # Gather embeddings
        emb_concat = np.empty((b, d * D), dtype=np.float32)
        for j in range(d):
            emb_concat[:, j*D:(j+1)*D] = emb[j, X_batch[:, j]]
        # Hidden layer
        h = emb_concat @ W1 + b1
        h = np.maximum(h, 0)  # ReLU
        # Output
        logits = h @ W2 + b2
        return emb_concat, h, logits

    def loss_grad(logits, y_batch):
        # Softmax cross-entropy gradient
        b = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_batch] -= 1.0
        probs /= b
        return probs  # dL/dlogits

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            b = len(idx)

            # Forward
            emb_concat, h, logits = forward(X_batch)
            # Loss gradient
            dlogits = loss_grad(logits, y_batch)  # (b, C)

            # Backprop
            # Output layer
            dW2 = h.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dh = dlogits @ W2.T  # (b, H)
            # ReLU
            dh[h <= 0] = 0.0
            # Hidden layer
            dW1 = emb_concat.T @ dh + L2 * W1
            db1 = dh.sum(axis=0)
            demb_concat = dh @ W1.T  # (b, d*D)
            # Embeddings gradient
            demb = np.zeros_like(emb)
            for j in range(d):
                # demb_concat[:, j*D:(j+1)*D] has gradient for position j
                grad_j = demb_concat[:, j*D:(j+1)*D]
                # Accumulate via scatter add
                np.add.at(demb[j], X_batch[:, j], grad_j)

            grads = [demb, dW1, db1, dW2, db2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Header: magic, d, D, H, C (5 int32)
    header = struct.pack("<5i", 0x434F4E43, d, D, H, C)
    # Data in order: emb, W1, b1, W2, b2
    data = (
        emb.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + data)

if __name__ == "__main__":
    main()
```
```c
/* label-concat-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x434F4E43, int32 d,D,H,C; float32 embeddings[d*256*D], W1[(d*D)*H], b1[H], W2[H*C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x434F4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || D != 32 || H != 128 || C != 65) {
        fprintf(stderr, "unexpected dimensions: d=%d D=%d H=%d C=%d\n", d, D, H, C);
        return 3;
    }
    long expected_floats = (long)d * 256 * D + (long)d * D * H + H + (long)H * C + C;
    if (nw != 20 + 4 * expected_floats) {
        fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, 20 + 4 * expected_floats);
        return 3;
    }
    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += (long)d * 256 * D;
    const float *W1 = p; p += (long)d * D * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            memcpy(concat + j * D, e, D * sizeof(float));
        }

        // Hidden layer: ReLU(concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            const float *w = W1 + (long)h;  // W1 is (d*D) x H, stored row-major? In train.py: W1 shape (d*D, H), so row-major: W1[row, col] = W1[row*H + col]. But we did h.T @ W1? Wait.
            // In train.py: h = emb_concat @ W1 + b1, where emb_concat (b, d*D), W1 (d*D, H). So W1 is row-major: each row is input feature, each column is hidden unit.
            // So W1[input_idx * H + h] is the weight for input_idx to hidden h.
            // We'll compute correctly:
        }
        // Let's recompute with proper indexing.
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < d * D; idx++) {
                sum += concat[idx] * W1[(long)idx * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: logits = hidden * W2 + b2
        // W2 shape (H, C) row-major: W2[h * C + c]
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```