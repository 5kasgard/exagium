```hypothesis
Family: label-embmlp (embedding + one-hidden-layer MLP). Each of the 16 context positions gets a learned 32-dim embedding; the 16 embeddings are summed, passed through a 64-unit ReLU layer, then a 65-class linear output. This captures positional n-gram interactions non-linearly with far fewer multiply-adds than the 4096-dim one-hot linear model (≈6.7k vs 266k per item), so it should be both more accurate and faster. Failure: dev accuracy ≤ 0.3375 (label-linear) or instructions/item ≥ 7359.
```

```python
"""label-embmlp: Embedding + 1-hidden-layer MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x454D424D, d=16, D=32, H=64, C=65; then float32 arrays:
emb[d*256*D], W1[D*H], b1[H], W2[H*C], b2[C] (all little-endian)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on last 20% of train.in)
D = 32          # embedding dimension
H = 64          # hidden layer size
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Embeddings: (d, 256, D) -> flatten to (d*256, D)
    emb = (rng.normal(0, 0.01, (d * 256, D))).astype(np.float32)
    # Hidden layer weights
    W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Output layer weights
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute position offsets for embedding indices
    pos_offset = (np.arange(d, dtype=np.int32) * 256).reshape(1, d)  # (1, d)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yb = y[idx]                 # (B,)
            B = xb.shape[0]

            # Embedding indices: (B, d)
            indices = xb.astype(np.int32) + pos_offset
            # Sum embeddings: (B, D)
            emb_sum = emb[indices].sum(axis=1)

            # Forward
            h_pre = emb_sum @ W1 + b1                 # (B, H)
            h = np.maximum(h_pre, 0)                  # ReLU
            logits = h @ W2 + b2                      # (B, C)
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B                                 # (B, C)

            # Backward
            # Output layer
            dW2 = h.T @ probs + L2 * W2                # (H, C)
            db2 = probs.sum(axis=0)                    # (C,)
            dh = probs @ W2.T                          # (B, H)
            dh[h_pre <= 0] = 0.0                       # ReLU gradient

            # Hidden layer
            dW1 = emb_sum.T @ dh + L2 * W1             # (D, H)
            db1 = dh.sum(axis=0)                       # (H,)
            demb_sum = dh @ W1.T                       # (B, D)

            # Embedding gradients: scatter-add demb_sum to each position's embedding
            demb = np.zeros_like(emb)                  # (d*256, D)
            for j in range(d):
                np.add.at(demb, indices[:, j], demb_sum)
            demb += L2 * emb

            grads = [demb, dW1, db1, dW2, db2]
            t += 1
            beta1, beta2 = 0.9, 0.999
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x454D424D  # 'EMBM'
    header = struct.pack("<5i", magic, d, D, H, C)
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
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * D + (long)D * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * D;
    const float *b1 = W1 + (long)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Sum embeddings for the 16 positions */
        memset(emb_sum, 0, sizeof(float) * D);
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            for (int v = 0; v < D; v++) emb_sum[v] += e[v];
        }

        /* Hidden layer: ReLU(emb_sum * W1 + b1) */
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int v = 0; v < D; v++) sum += emb_sum[v] * W1[(long)v * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        /* Output layer: hidden * W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_sum); free(hidden); free(logits);
    return 0;
}
```