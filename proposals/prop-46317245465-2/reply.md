```hypothesis
We propose "label-embmlp": positional byte embeddings (16 positions × 256 values × E dims) fed into a single ReLU hidden layer of size H, then a linear output to 65 classes. Embeddings capture character similarities and reduce input dimensionality from 4096 (one-hot) to 16·E (e.g., 256), while the hidden layer models non-linear context interactions. This should exceed label-linear's 0.3375 dev accuracy at similar inference cost (≈10k Ir/item). If dev accuracy ≤0.3375 or instructions/item >15000, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split)
E = 16          # embedding dimension per position
H = 128         # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embeddings: (d, 256, E)
    emb = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)
    # W1: (d*E, H)
    W1 = rng.normal(0, math.sqrt(2.0/(d*E)), size=(d*E, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    # W2: (H, C)
    W2 = rng.normal(0, math.sqrt(2.0/H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state: m, v for each param
    state = [(np.zeros_like(p, dtype=np.float32), np.zeros_like(p, dtype=np.float32)) for p in params]

    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]  # (B, d)
            y_batch = y[idx]  # (B,)

            # Forward
            # Embedding lookup: (B, d, E)
            emb_batch = emb[np.arange(d)[None, :], x_batch]  # (B, d, E)
            flat = emb_batch.reshape(len(idx), -1)  # (B, d*E)
            hidden = flat @ W1 + b1  # (B, H)
            hidden_relu = np.maximum(hidden, 0)
            logits = hidden_relu @ W2 + b2  # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(idx)), y_batch] -= 1.0
            grad_logits = probs / len(idx)  # (B, C)

            # Backprop
            grad_W2 = hidden_relu.T @ grad_logits  # (H, C)
            grad_b2 = grad_logits.sum(axis=0)  # (C,)
            grad_hidden_relu = grad_logits @ W2.T  # (B, H)
            grad_hidden = grad_hidden_relu * (hidden > 0)  # (B, H)
            grad_W1 = flat.T @ grad_hidden  # (d*E, H)
            grad_b1 = grad_hidden.sum(axis=0)  # (H,)
            grad_flat = grad_hidden @ W1.T  # (B, d*E)
            grad_emb_batch = grad_flat.reshape(len(idx), d, E)  # (B, d, E)
            # Aggregate embedding gradients
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, (np.arange(d)[None, :], x_batch), grad_emb_batch)

            # L2 regularization gradients
            grad_W1 += L2 * W1
            grad_W2 += L2 * W2
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # Magic: 0x454D424D (EMBM)
    # Header: magic, d, E, H, C (5 int32)
    header = struct.pack("<5i", 0x454D424D, d, E, H, C)
    # Order: emb (d,256,E), W1 (d*E, H), b1 (H), W2 (H, C), b2 (C)
    # All float32 little-endian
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
    uint32_t k = buf[*pos] | (buf[*pos+1] << 8) | (buf[*pos+2] << 16) | ((uint32_t)buf[*pos+3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8) & 255, (k>>16) & 255, (k>>24) & 255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    long N = atol(argv[3]);
    unsigned char *w = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)w;
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    // Compute expected size
    long expected = 20
        + 4L * d * 256 * E
        + 4L * d * E * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    // Pointers to parameters
    float *emb = (float *)(w + 20);
    float *W1 = emb + d * 256 * E;
    float *b1 = W1 + d * E * H;
    float *W2 = b1 + H;
    float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;

    // Allocate buffers
    float *flat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and flatten
        for (int j = 0; j < d; j++) {
            const float *e = emb + (j * 256 + xi[j]) * E;
            memcpy(flat + j * E, e, E * sizeof(float));
        }

        // Hidden layer: flat (d*E) -> hidden (H)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int i = 0; i < d*E; i++) {
                sum += flat[i] * W1[i * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f; // ReLU
        }

        // Output layer: hidden (H) -> logits (C)
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[h * C + c]; // W2 is (H, C) row-major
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

    free(flat);
    free(hidden);
    free(logits);
    if (x) free(x);
    free(w);
    return 0;
}
```