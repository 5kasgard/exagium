```hypothesis
Family: label-embed (character embedding MLP with positional embeddings).
Why: Sharing embeddings across 16 context positions drastically reduces parameters vs per-position one-hot (label-linear), enabling better generalization on 24k tiny-shakespeare sequences. Positional embeddings preserve order. A two-layer ReLU MLP on top captures non-linear interactions. This simple architecture often beats n-gram models on character-level LM when tuned.
Failure signal: Dev accuracy ≤ 0.5157 (Kneser-Ney) or inference cost > 2× label-linear.
```

```python
"""label-embed: character embedding MLP with positional embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: embed[256,D] + pos_embed[16,D] -> flatten(16*D) -> ReLU(H) -> linear(65).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=80. Exports flat binary: magic, d,D,H,C, then float32 arrays."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on tuning split conceptually, fixed here)
D = 64          # embedding dimension
H = 256         # hidden size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 80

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
    embed = (rng.normal(0, 0.02, (256, D))).astype(np.float32)
    pos_embed = (rng.normal(0, 0.02, (d, D))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * D)), (d * D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [embed, pos_embed, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute one-hot for y
    y_onehot = np.zeros((n, C), np.float32)
    y_onehot[np.arange(n), y] = 1.0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yb = y_onehot[idx]          # (B, C)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, D)
            emb_seq = embed[xb] + pos_embed[None, :, :]   # broadcasting
            flat = emb_seq.reshape(B, d * D)              # (B, d*D)
            h_pre = flat @ W1 + b1                        # (B, H)
            h = np.maximum(h_pre, 0)                      # ReLU
            logits = h @ W2 + b2                          # (B, C)

            # Softmax + cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = (probs - yb) / B                    # (B, C)

            # Backprop
            dW2 = h.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dh = dlogits @ W2.T                           # (B, H)
            dh_relu = dh * (h_pre > 0)
            dW1 = flat.T @ dh_relu + L2 * W1
            db1 = dh_relu.sum(axis=0)
            dflat = dh_relu @ W1.T                        # (B, d*D)
            demb_seq = dflat.reshape(B, d, D)             # (B, d, D)

            # Gradients for embed and pos_embed
            dembed = np.zeros_like(embed)
            dpos_embed = np.zeros_like(pos_embed)
            # Accumulate over batch and positions
            for i in range(d):
                np.add.at(dembed, xb[:, i], demb_seq[:, i, :])
                dpos_embed[i] += demb_seq[:, i, :].sum(axis=0)
            dembed += L2 * embed
            dpos_embed += L2 * pos_embed

            grads = [dembed, dpos_embed, dW1, db1, dW2, db2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic: 0x454D4245 ('EMBE' little-endian)
    magic = 0x454D4245
    header = struct.pack("<5i", magic, d, D, H, C)
    # Order: embed, pos_embed, W1, b1, W2, b2
    body = (embed.astype("<f4").tobytes() +
            pos_embed.astype("<f4").tobytes() +
            W1.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D4245, d=16, D, H, C=65
 *   float32 embed[256*D], pos_embed[d*D], W1[d*D*H], b1[H], W2[H*C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x454D4245) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected file size
    long expected = 20
        + 4L * (256L * D + d * D + d * D * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *pos_embed = embed + 256L * D;
    const float *W1 = pos_embed + d * D;
    const float *b1 = W1 + d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb_seq = (float *)malloc(d * D * sizeof(float));
    float *h = (float *)malloc(H * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));
    if (!emb_seq || !h || !logits) { fprintf(stderr, "malloc failed\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + positional embedding
        for (int p = 0; p < d; p++) {
            const float *e = embed + xi[p] * D;
            const float *pe = pos_embed + p * D;
            float *dst = emb_seq + p * D;
            for (int j = 0; j < D; j++) dst[j] = e[j] + pe[j];
        }

        // Dense1: emb_seq (d*D) -> h (H) with ReLU
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            const float *w = W1 + u; // column-major? W1 is (d*D, H) row-major in Python: W1[k*H + u]
            for (int k = 0; k < d * D; k++) sum += emb_seq[k] * w[k * H];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Dense2: h (H) -> logits (C)
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            const float *w = W2 + c; // W2 is (H, C) row-major: W2[u*C + c]
            for (int u = 0; u < H; u++) sum += h[u] * w[u * C];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_seq); free(h); free(logits);
    if (x) free(x);
    return 0;
}
```