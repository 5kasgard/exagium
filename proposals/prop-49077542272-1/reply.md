```hypothesis
Family: label-embedmlp – a position-aware embedding MLP with one hidden ReLU layer.
Why: The 16-byte context benefits from learned positional embeddings and nonlinear feature interactions that n-gram models cannot capture efficiently, while staying small enough for fast inference.
Failure: If dev accuracy ≤ 0.5157 (label-kn) or inference cost exceeds 10000 Ir/item.
```

```python
"""label-embedmlp: position-aware embedding MLP for next-character prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only."""
import json
import math
import struct
import sys

import numpy as np

# Fixed hyperparameters (no external tuning)
SEED = 1
E = 32          # embedding dimension per position
H = 128         # hidden layer size
BATCH = 256
EPOCHS = 20
LR = 1e-3
L2 = 1e-5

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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65, "Unexpected card configuration"

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embeddings: [d, 256, E]
    embeddings = (rng.normal(0, math.sqrt(1.0 / E), size=(d, 256, E))).astype(np.float32)
    # hidden weights: [d*E, H]
    W1 = (rng.normal(0, math.sqrt(2.0 / (d*E)), size=(d*E, H))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    # output weights: [H, C]
    W2 = (rng.normal(0, math.sqrt(2.0 / H), size=(H, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [embeddings, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute concatenated embedding indices for fast forward? We'll do on-the-fly.
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # [B, d]
            yb = y[idx]          # [B]
            B = len(yb)

            # Forward: build concatenated embeddings [B, d*E]
            concat = np.zeros((B, d*E), dtype=np.float32)
            for j in range(d):
                concat[:, j*E:(j+1)*E] = embeddings[j, xb[:, j], :]

            # Hidden layer
            hidden_pre = concat @ W1 + b1          # [B, H]
            hidden = np.maximum(hidden_pre, 0)     # ReLU

            # Output layer
            logits = hidden @ W2 + b2              # [B, C]

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B                # [B, C]

            # Backprop
            grad_W2 = hidden.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_hidden = grad_logits @ W2.T
            grad_hidden[hidden_pre <= 0] = 0.0     # ReLU gradient
            grad_W1 = concat.T @ grad_hidden + L2 * W1
            grad_b1 = grad_hidden.sum(axis=0)
            # Embedding gradients: scatter-add
            grad_embeddings = np.zeros_like(embeddings)
            for j in range(d):
                np.add.at(grad_embeddings[j], xb[:, j], grad_hidden[:, j*E:(j+1)*E])
            grad_embeddings += L2 * embeddings

            grads = [grad_embeddings, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights.bin
    # Header: magic, d, E, H, C (5 int32)
    magic = 0x4E4E4D4C  # 'N','N','M','L' little-endian
    header = struct.pack("<5i", magic, d, E, H, C)
    # Parameters in order: embeddings, W1, b1, W2, b2 (all float32 little-endian)
    body = b""
    body += embeddings.astype("<f4").tobytes()
    body += W1.astype("<f4").tobytes()
    body += b1.astype("<f4").tobytes()
    body += W2.astype("<f4").tobytes()
    body += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte class index (0..64).
 * Weights format: magic(0x4E4E4D4C), d, E, H, C (int32), then float32 arrays:
 *   embeddings[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C] */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END); *len = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *rec = buf + *pos + 4;
    *pos += 4 + k;
    return rec;
}

static void put_rec(FILE *f, const unsigned char *rec, uint32_t k) {
    unsigned char hdr[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(hdr, 1, 4, f);
    fwrite(rec, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    long N = atol(argv[3]);

    int32_t *hdr = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hdr[0] != 0x4E4E4D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], E = hdr[2], H = hdr[3], C = hdr[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 256 * E * 4
        + (size_t)d * E * H * 4
        + (size_t)H * 4
        + (size_t)H * C * 4
        + (size_t)C * 4;
    if ((size_t)nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hdr + 5);
    const float *embeddings = p; p += d * 256 * E;
    const float *W1 = p; p += d * E * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;

    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;

    float *concat = malloc((size_t)d * E * sizeof(float));
    float *hidden = malloc((size_t)H * sizeof(float));
    float *scores = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build concatenated embeddings
        for (int j = 0; j < d; j++) {
            const float *src = embeddings + ((size_t)j * 256 + xi[j]) * E;
            float *dst = concat + j * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // Hidden layer: ReLU(concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int k = 0; k < d * E; k++) acc += concat[k] * W1[(size_t)k * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(size_t)h * C + c];
            scores[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(concat); free(hidden); free(scores);
    if (xbuf) free(xbuf);
    free(hdr);
    return 0;
}
```