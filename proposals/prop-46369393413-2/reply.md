```hypothesis
Family: label-embed-mlp. Learns per-position byte embeddings (dim E) followed by one ReLU hidden layer (size H) and a linear output. Embeddings capture character similarities and positional context, improving over one-hot linear models. If dev accuracy does not exceed label-linear (0.3375) or inference cost exceeds label-gbdt, the approach fails.
```

```python
"""label-embed-mlp: per-position embeddings + one ReLU hidden layer for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x454D424C, d, E, H, C; float32 embeddings[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 16          # embedding dimension per position
H = 64          # hidden layer size (0 for linear)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50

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

    # Embeddings: (d, 256, E)
    scale = math.sqrt(3.0 / E)
    emb = (rng.uniform(-scale, scale, (d, 256, E))).astype(np.float32)

    # Hidden layer
    if H:
        W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        W2 = (rng.uniform(-1, 1, (d * E, C)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W2, b2]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (batch, d) uint8
        batch = Xb.shape[0]
        # Gather embeddings
        e = np.stack([emb[j, Xb[:, j]] for j in range(d)], axis=1)  # (batch, d, E)
        flat = e.reshape(batch, d * E)
        if H:
            hidden = flat @ W1 + b1
            hidden = np.maximum(hidden, 0, dtype=np.float32)
            logits = hidden @ W2 + b2
        else:
            logits = flat @ W2 + b2
        return logits, flat if H else None, e if H else None

    def backward(logits, yb, flat, e):
        batch = logits.shape[0]
        # Softmax gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(batch), yb] -= 1.0
        grad_logits = probs / batch  # (batch, C)

        if H:
            grad_W2 = flat.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_hidden = grad_logits @ W2.T
            grad_hidden[flat <= 0] = 0.0  # ReLU derivative
            grad_W1 = flat.T @ grad_hidden + L2 * W1
            grad_b1 = grad_hidden.sum(axis=0)
            grad_flat = grad_hidden @ W1.T
            # Backprop to embeddings
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                idx = Xb[:, j]
                np.add.at(grad_emb[j], idx, grad_flat[:, j * E:(j + 1) * E])
            return [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
        else:
            grad_W2 = flat.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_flat = grad_logits @ W2.T
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                idx = Xb[:, j]
                np.add.at(grad_emb[j], idx, grad_flat[:, j * E:(j + 1) * E])
            return [grad_emb, grad_W2, grad_b2]

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, flat, e = forward(Xb)
            grads = backward(logits, yb, flat, e)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x454D424C  # 'EMBL'
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    if H:
        out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class index per record.
 * Weights format: magic 0x454D424C, d, E, H, C; embeddings[d][256][E], (W1[d*E][H], b1[H]), W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d < 1 || E < 1 || H < 0) { fprintf(stderr, "bad header\n"); return 3; }

    size_t emb_sz = (size_t)d * 256 * E;
    size_t w1_sz = H ? (size_t)d * E * H : 0;
    size_t b1_sz = H ? H : 0;
    size_t w2_sz = (size_t)(H ? H : d * E) * C;
    size_t b2_sz = C;
    size_t total_floats = emb_sz + w1_sz + b1_sz + w2_sz + b2_sz;
    if (nw != 20 + (long)total_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + emb_sz;
    const float *b1 = W1 + w1_sz;
    const float *W2 = b1 + b1_sz;
    const float *b2 = W2 + w2_sz;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * (size_t)d * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((size_t)j * 256 + xi[j]) * E;
            memcpy(flat + j * E, e, E * sizeof(float));
        }

        if (H) {
            // Hidden layer: ReLU(flat @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int f = 0; f < d * E; f++) sum += flat[f] * W1[(size_t)f * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // Output layer
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
                logits[c] = sum;
            }
        } else {
            // Linear output
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int f = 0; f < d * E; f++) sum += flat[f] * W2[(size_t)f * C + c];
                logits[c] = sum;
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```