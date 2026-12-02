```hypothesis
Family: label-embed-mlp — per-position byte embeddings (32-dim) concatenated and fed through a two-layer MLP (256 ReLU hidden units). This learns distributed representations of characters and their interactions, capturing longer-range dependencies better than fixed-order n-grams. It should beat Kneser-Ney (0.5157) because neural embeddings generalize across similar contexts. If dev accuracy ≤ 0.5157, the model fails to improve on the n-gram baseline.
```

```python
"""label-embed-mlp: per-position embeddings + 2-layer MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic=0x454D4244, d, embed_dim, hidden_dim, C (int32 each)
  embed[d][256][embed_dim] (float32)
  W1[d*embed_dim][hidden_dim], b1[hidden_dim]
  W2[hidden_dim][C], b2[C]
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
EMBED_DIM = 32
HIDDEN_DIM = 256
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 20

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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = [rng.normal(0, 0.01, (256, EMBED_DIM)).astype(np.float32) for _ in range(d)]
    W1 = rng.normal(0, math.sqrt(2.0 / (d * EMBED_DIM)), (d * EMBED_DIM, HIDDEN_DIM)).astype(np.float32)
    b1 = np.zeros(HIDDEN_DIM, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / HIDDEN_DIM), (HIDDEN_DIM, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = embed + [W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot targets for loss? We'll compute gradients directly.
    for epoch in range(MAX_EPOCHS):
        if epoch * n >= SAMPLES:
            break
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            # Forward
            emb_out = np.empty((bs, d * EMBED_DIM), np.float32)
            for j in range(d):
                emb_out[:, j*EMBED_DIM:(j+1)*EMBED_DIM] = embed[j][xb[:, j]]
            h_pre = emb_out @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs

            # Backward
            grad_W2 = h.T @ probs
            grad_b2 = probs.sum(axis=0)
            grad_h = probs @ W2.T
            grad_h[h_pre <= 0] = 0.0
            grad_W1 = emb_out.T @ grad_h
            grad_b1 = grad_h.sum(axis=0)
            grad_emb_out = grad_h @ W1.T

            # Embedding gradients
            grad_embed = []
            for j in range(d):
                g = np.zeros((256, EMBED_DIM), np.float32)
                np.add.at(g, xb[:, j], grad_emb_out[:, j*EMBED_DIM:(j+1)*EMBED_DIM])
                grad_embed.append(g)

            # Collect gradients
            grads = grad_embed + [grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update with L2
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr = gr + L2 * p
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x454D4244  # "EMBD"
    header = struct.pack("<5i", magic, d, EMBED_DIM, HIDDEN_DIM, C)
    body = bytearray()
    for e in embed:
        body += e.astype("<f4").tobytes()
    body += W1.astype("<f4").tobytes()
    body += b1.astype("<f4").tobytes()
    body += W2.astype("<f4").tobytes()
    body += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp inference: ./infer weights.bin in.rec N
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], embed_dim = hd[2], hidden_dim = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    size_t embed_size = (size_t)d * 256 * embed_dim;
    size_t W1_size = (size_t)d * embed_dim * hidden_dim;
    size_t b1_size = hidden_dim;
    size_t W2_size = (size_t)hidden_dim * C;
    size_t b2_size = C;
    long expected = 20 + 4L * (embed_size + W1_size + b1_size + W2_size + b2_size);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(wb + 20);
    float *embed = ptr; ptr += embed_size;
    float *W1 = ptr; ptr += W1_size;
    float *b1 = ptr; ptr += b1_size;
    float *W2 = ptr; ptr += W2_size;
    float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * embed_dim);
    float *hidden = malloc(sizeof(float) * hidden_dim);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((size_t)j * 256 + xi[j]) * embed_dim;
            memcpy(emb_concat + j * embed_dim, e, embed_dim * sizeof(float));
        }

        // Hidden layer: h = relu(emb_concat @ W1 + b1)
        for (int h = 0; h < hidden_dim; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * embed_dim; k++) {
                sum += emb_concat[k] * W1[(size_t)k * hidden_dim + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < hidden_dim; h++) {
                sum += hidden[h] * W2[(size_t)h * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_concat); free(hidden); free(logits);
    free(wb); if (x) free(x);
    return 0;
}
```