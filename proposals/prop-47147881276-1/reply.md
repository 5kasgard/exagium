```hypothesis
Family: label-embed-mlp. A small MLP with learned byte embeddings (32-dim) for each of the 16 context positions, followed by two dense layers (256 ReLU, 65 linear). Embeddings capture character similarities; deeper network models high-order interactions beyond n-grams. Fixed context of 16 bytes matches the task. If dev accuracy ≤ 0.5157, the approach fails to beat Kneser-Ney.
```

```python
"""label-embed-mlp: MLP with byte embeddings for 16-byte context.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: Embedding(256, 32) -> concat(16*32=512) -> Dense(256, ReLU) -> Dense(65).
Adam lr=1e-3, L2=1e-5, batch=64, epochs=60. Weights exported as little-endian float32."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
SEED = 1
EMB_DIM = 32
HIDDEN = 256
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 60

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
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Model parameters
    rng = np.random.default_rng(SEED)
    # Embedding: 256 x EMB_DIM
    scale_emb = math.sqrt(6.0 / (256 + EMB_DIM))
    Emb = (rng.uniform(-1, 1, (256, EMB_DIM)) * scale_emb).astype(np.float32)
    # Dense1: (d*EMB_DIM) x HIDDEN
    in_dim = d * EMB_DIM
    scale1 = math.sqrt(6.0 / (in_dim + HIDDEN))
    W1 = (rng.uniform(-1, 1, (in_dim, HIDDEN)) * scale1).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    # Dense2: HIDDEN x C
    scale2 = math.sqrt(6.0 / (HIDDEN + C))
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * scale2).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [Emb, W1, b1, W2, b2]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, d)
            yb = y[idx]                # (B,)
            B = xb.shape[0]
            # Forward
            # Embedding lookup: (B, d, EMB_DIM)
            emb_x = Emb[xb]            # (B, d, E)
            x_flat = emb_x.reshape(B, -1)  # (B, in_dim)
            h_pre = x_flat @ W1 + b1   # (B, HIDDEN)
            h = np.maximum(h_pre, 0)   # ReLU
            logits = h @ W2 + b2       # (B, C)
            # Softmax + cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B    # (B, C)
            # Backprop
            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h[h_pre <= 0] = 0.0   # ReLU gradient
            grad_W1 = x_flat.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            # Embedding gradient: scatter-add
            grad_emb = np.zeros_like(Emb)
            # grad_h shape (B, HIDDEN), W1 shape (in_dim, HIDDEN) -> grad_x_flat = grad_h @ W1.T (B, in_dim)
            grad_x_flat = grad_h @ W1.T  # (B, in_dim)
            grad_x_flat = grad_x_flat.reshape(B, d, EMB_DIM)
            # Accumulate per byte index
            np.add.at(grad_emb, xb, grad_x_flat)
            # Adam update
            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Export weights
    # Magic: 0x454D424C ('LMBE' little-endian)
    magic = 0x454D424C
    out = struct.pack("<5i", magic, d, EMB_DIM, HIDDEN, C)
    out += Emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic(0x454D424C), d, E, H, C (int32 each),
 *   Emb[256][E], W1[d*E][H], b1[H], W2[H][C], b2[C] (all float32 little-endian). */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 32 || H != 256 || C != 65) {
        fprintf(stderr, "unexpected dimensions: d=%d E=%d H=%d C=%d\n", d, E, H, C);
        return 3;
    }
    long expected = 20
        + (long)256 * E * 4
        + (long)d * E * H * 4
        + (long)H * 4
        + (long)H * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *Emb = (const float *)(hd + 5);
    const float *W1 = Emb + 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup and concatenate
        for (int j = 0; j < d; j++) {
            const float *e = Emb + xi[j] * E;
            memcpy(emb_concat + j * E, e, E * sizeof(float));
        }
        // Dense1: hidden = ReLU(emb_concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < d * E; idx++) {
                sum += emb_concat[idx] * W1[(long)idx * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // Dense2: logits = hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```