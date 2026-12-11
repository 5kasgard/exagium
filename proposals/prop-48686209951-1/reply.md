```hypothesis
We propose label-embmlp: a position-aware embedding MLP. Each of the 16 context positions has a learned 32-dim embedding per byte (16×256×32 parameters). The 16 embeddings are summed, passed through a 64-unit ReLU layer, then a linear layer to 65 classes. This captures character similarities and positional patterns more efficiently than one-hot linear models and should exceed the 0.5157 accuracy of Kneser‑Ney while remaining fast at inference. If dev accuracy is below 0.45, the approach fails.
```

```python
"""label-embmlp: position-aware embedding MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
EMB_DIM = 32
HIDDEN = 64
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x454D424D  # 'EMBM' little-endian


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
    d = X.shape[1]          # 16
    C = card["classes"]     # 65
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 1.0 / math.sqrt(256), (d, 256, EMB_DIM))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / EMB_DIM), (EMB_DIM, HIDDEN))).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward: embedding sum
            emb_sum = np.zeros((B, EMB_DIM), np.float32)
            for pos in range(d):
                emb_sum += emb[pos, xb[:, pos], :]

            # Hidden layer
            hidden_pre = emb_sum @ W1 + b1
            hidden = np.maximum(hidden_pre, 0)

            # Output layer
            logits = hidden @ W2 + b2

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Backprop
            grad_W2 = hidden.T @ grad_logits
            grad_b2 = grad_logits.sum(axis=0)

            grad_hidden = grad_logits @ W2.T
            grad_hidden[hidden_pre <= 0] = 0

            grad_W1 = emb_sum.T @ grad_hidden
            grad_b1 = grad_hidden.sum(axis=0)

            grad_emb_sum = grad_hidden @ W1.T

            grad_emb = np.zeros_like(emb)
            for pos in range(d):
                np.add.at(grad_emb[pos], xb[:, pos], grad_emb_sum)

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            # L2 regularization on weights (not biases)
            grads[1] += L2 * W1
            grads[3] += L2 * W2
            # embeddings also get L2
            grads[0] += L2 * emb

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * gr * gr
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Write weights.bin
    # Header: magic, d, emb_dim, hidden, C
    header = struct.pack("<5i", MAGIC, d, EMB_DIM, HIDDEN, C)
    # Data: embeddings (d*256*EMB_DIM), W1 (EMB_DIM*HIDDEN), b1 (HIDDEN), W2 (HIDDEN*C), b2 (C)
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
/* label-embmlp inference: ./infer weights.bin in.rec N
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], emb_dim = hd[2], hidden = hd[3], C = hd[4];
    if (d != 16 || C != 65 || emb_dim <= 0 || hidden <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20 +
        (size_t)d * 256 * emb_dim * 4 +
        (size_t)emb_dim * hidden * 4 +
        (size_t)hidden * 4 +
        (size_t)hidden * C * 4 +
        (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (size_t)d * 256 * emb_dim;
    const float *b1 = W1 + (size_t)emb_dim * hidden;
    const float *W2 = b1 + hidden;
    const float *b2 = W2 + (size_t)hidden * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * emb_dim);
    float *hidden_arr = malloc(sizeof(float) * hidden);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding sum
        for (int e = 0; e < emb_dim; e++) emb_sum[e] = 0.0f;
        for (int p = 0; p < d; p++) {
            const float *ep = emb + ((size_t)p * 256 + xi[p]) * emb_dim;
            for (int e = 0; e < emb_dim; e++) emb_sum[e] += ep[e];
        }

        // hidden layer with ReLU
        for (int h = 0; h < hidden; h++) {
            float sum = b1[h];
            for (int e = 0; e < emb_dim; e++) sum += emb_sum[e] * W1[(size_t)e * hidden + h];
            hidden_arr[h] = sum > 0.0f ? sum : 0.0f;
        }

        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < hidden; h++) sum += hidden_arr[h] * W2[(size_t)h * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_sum); free(hidden_arr); free(logits);
    return 0;
}
```