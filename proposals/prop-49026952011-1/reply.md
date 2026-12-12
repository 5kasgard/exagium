```hypothesis
Family: label-rnn, a small recurrent neural network with byte embeddings.
Why: Character-level language modeling benefits from sequential processing; an RNN can capture dependencies across the 16-byte context better than n-grams or fixed-window MLPs, while staying tiny (≈10k parameters) and fast.
Failure indication: Dev accuracy ≤ 0.5157 (label‑kn) or inference cost per item exceeds label‑kn by more than 2×.
```

```python
"""label-rnn: small recurrent network with embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
D = 16          # embedding dimension
H = 64          # hidden size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x524E4E  # 'RNN'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy loss w.r.t logits, averaged over batch."""
    # logits: (batch, C), y: (batch,) int
    batch = logits.shape[0]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y] -= 1.0
    return probs / batch

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16

    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters (float32)
    E = (rng.standard_normal((C, D), dtype=np.float32) * math.sqrt(1.0 / C)).astype(np.float32)
    W_xh = (rng.standard_normal((D, H), dtype=np.float32) * math.sqrt(2.0 / (D + H))).astype(np.float32)
    W_hh = (rng.standard_normal((H, H), dtype=np.float32) * math.sqrt(2.0 / (H + H))).astype(np.float32)
    b_h = np.zeros(H, dtype=np.float32)
    W_hy = (rng.standard_normal((H, C), dtype=np.float32) * math.sqrt(2.0 / (H + C))).astype(np.float32)
    b_y = np.zeros(C, dtype=np.float32)

    params = [E, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]          # (b, 16)
            y_batch = y[idx]          # (b,)
            bsize = x_batch.shape[0]

            # Forward pass: store hidden states and pre-activations
            h = np.zeros((bsize, H), dtype=np.float32)
            h_list = []
            a_list = []
            for step in range(d):
                x_t = x_batch[:, step]                 # (b,)
                e_t = E[x_t]                           # (b, D)
                a = e_t @ W_xh + h @ W_hh + b_h        # (b, H)
                h = np.tanh(a, dtype=np.float32)
                h_list.append(h.copy())
                a_list.append(a)

            logits = h @ W_hy + b_y                    # (b, C)
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)  # (b, C)

            # Gradients for output layer
            grad_W_hy = h_list[-1].T @ grad_logits
            grad_b_y = grad_logits.sum(axis=0)

            # Backprop through time
            dh = grad_logits @ W_hy.T                  # (b, H)
            grad_W_xh = np.zeros_like(W_xh)
            grad_W_hh = np.zeros_like(W_hh)
            grad_b_h = np.zeros_like(b_h)
            grad_E = np.zeros_like(E)

            for step in reversed(range(d)):
                a = a_list[step]
                h_prev = h_list[step - 1] if step > 0 else np.zeros((bsize, H), dtype=np.float32)
                e_t = E[x_batch[:, step]]

                # tanh derivative
                da = dh * (1.0 - np.tanh(a) ** 2)      # (b, H)

                grad_b_h += da.sum(axis=0)
                grad_W_xh += e_t.T @ da
                grad_W_hh += h_prev.T @ da
                de_t = da @ W_xh.T                     # (b, D)
                # Accumulate embedding gradients
                np.add.at(grad_E, x_batch[:, step], de_t)

                dh = da @ W_hh.T

            # Add L2 regularization gradients
            grad_E += L2 * E
            grad_W_xh += L2 * W_xh
            grad_W_hh += L2 * W_hh
            grad_W_hy += L2 * W_hy
            # b_h, b_y have no L2

            grads = [grad_E, grad_W_xh, grad_W_hh, grad_b_h, grad_W_hy, grad_b_y]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1.0 - 0.9 ** t)
                v_hat = v[i] / (1.0 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Header: magic, d, D, H, C (5 int32)
    header = struct.pack("<5i", MAGIC, d, D, H, C)
    # Weights in order: E, W_xh, W_hh, b_h, W_hy, b_y (all float32 little-endian)
    weight_bytes = b""
    for p in params:
        weight_bytes += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + weight_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x524E4E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }

    size_t expected = 20
        + (size_t)C * D * sizeof(float)
        + (size_t)D * H * sizeof(float)
        + (size_t)H * H * sizeof(float)
        + (size_t)H * sizeof(float)
        + (size_t)H * C * sizeof(float)
        + (size_t)C * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += C * D;
    const float *W_xh = p; p += D * H;
    const float *W_hh = p; p += H * H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += H * C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *emb = malloc(D * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            unsigned char byte = xi[step];
            const float *e = E + (size_t)byte * D;
            /* h_new = tanh(e @ W_xh + h @ W_hh + b_h) */
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < D; k2++) sum += e[k2] * W_xh[(size_t)k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hh[(size_t)k2 * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        /* logits = h @ W_hy + b_y */
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[(size_t)j * C + c];
            logits[c] = sum;
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(h_new); free(logits); free(emb);
    return 0;
}
```