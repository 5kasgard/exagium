```hypothesis
We propose a new family "label-embmlp" that learns position-specific byte embeddings (16 positions × 256 values × 32 dimensions) followed by a one-hidden-layer MLP (128 ReLU units). This architecture captures distributed representations of characters and their non-linear interactions, which are essential for language modeling. Unlike n-gram models, it generalizes across similar contexts via embeddings and can model longer-range dependencies within the 16-byte window. If dev accuracy does not exceed 0.5157 (the label-kn baseline), the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on the tuning split (last 20% of train.in)
SEED = 1
EMB_DIM = 32
HIDDEN_SIZE = 128
LR = 1e-3
L2 = 1e-5
BATCH = 256
EPOCHS = 30

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embeddings = (rng.normal(0, 1.0 / math.sqrt(EMB_DIM), (d, 256, EMB_DIM))).astype(np.float32)
    fan_in = d * EMB_DIM
    W1 = (rng.normal(0, math.sqrt(2.0 / fan_in), (fan_in, HIDDEN_SIZE))).astype(np.float32)
    b1 = np.zeros(HIDDEN_SIZE, dtype=np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / HIDDEN_SIZE), (HIDDEN_SIZE, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [embeddings, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = x_batch.shape[0]

            # Forward: concatenate embeddings
            inp = np.empty((B, d * EMB_DIM), dtype=np.float32)
            for j in range(d):
                inp[:, j * EMB_DIM:(j + 1) * EMB_DIM] = embeddings[j][x_batch[:, j]]

            hidden = inp @ W1 + b1
            hidden_relu = np.maximum(hidden, 0)
            logits = hidden_relu @ W2 + b2

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            # Backprop
            grad_W2 = hidden_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)

            grad_hidden_relu = grad_logits @ W2.T
            grad_hidden = grad_hidden_relu * (hidden > 0)

            grad_W1 = inp.T @ grad_hidden + L2 * W1
            grad_b1 = grad_hidden.sum(axis=0)

            grad_inp = grad_hidden @ W1.T

            grad_embeddings = np.zeros_like(embeddings)
            for j in range(d):
                g = grad_inp[:, j * EMB_DIM:(j + 1) * EMB_DIM]
                idx_j = x_batch[:, j]
                np.add.at(grad_embeddings[j], idx_j, g)
            grad_embeddings += L2 * embeddings

            grads = [grad_embeddings, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights: magic, d, C, EMB_DIM, HIDDEN_SIZE, then arrays
    magic = 0x454D424D  # 'EMBM'
    header = struct.pack("<5i", magic, d, C, EMB_DIM, HIDDEN_SIZE)
    out = (header +
           embeddings.astype("<f4").tobytes() +
           W1.astype("<f4").tobytes() +
           b1.astype("<f4").tobytes() +
           W2.astype("<f4").tobytes() +
           b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], EMB_DIM = hd[3], HIDDEN_SIZE = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    long expected = 20
        + (long)d * 256 * EMB_DIM * 4
        + (long)d * EMB_DIM * HIDDEN_SIZE * 4
        + (long)HIDDEN_SIZE * 4
        + (long)HIDDEN_SIZE * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *embeddings = (const float *)(hd + 5);
    const float *W1 = embeddings + (long)d * 256 * EMB_DIM;
    const float *b1 = W1 + (long)d * EMB_DIM * HIDDEN_SIZE;
    const float *W2 = b1 + HIDDEN_SIZE;
    const float *b2 = W2 + (long)HIDDEN_SIZE * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *inp = malloc(sizeof(float) * d * EMB_DIM);
    float *hidden = malloc(sizeof(float) * HIDDEN_SIZE);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            const float *emb = embeddings + ((long)j * 256 + xi[j]) * EMB_DIM;
            memcpy(inp + j * EMB_DIM, emb, EMB_DIM * sizeof(float));
        }

        for (int h = 0; h < HIDDEN_SIZE; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < d * EMB_DIM; idx++) {
                sum += inp[idx] * W1[(long)idx * HIDDEN_SIZE + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < HIDDEN_SIZE; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(inp);
    free(hidden);
    free(logits);
    if (x) free(x);
    return 0;
}
```