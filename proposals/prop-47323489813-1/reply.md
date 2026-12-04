```hypothesis
Family: label-embmlp — a shallow feedforward network with learned byte embeddings and positional embeddings.
Why: Character-level prediction from 16 bytes benefits from distributed representations that capture similarities between bytes and position-specific patterns, which n-gram count-based models cannot generalize. A hidden layer of 128 ReLU units on top of 32‑dim embeddings (≈82k parameters) fits in L1 cache for fast inference.
Failure: If dev accuracy ≤ 0.5157 (label‑kn) or inference cost exceeds label‑kn by >2×, the hypothesis is not supported.
```

```python
"""label-embmlp: Embedding + MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
D = 32          # embedding dimension
H = 128         # hidden layer size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50     # fixed epochs; training set ~24k items

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    ctx_len = card["input"]["bytes"]          # 16
    C = card["classes"]                       # 65
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, ctx_len)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    token_emb = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    pos_emb   = (rng.normal(0, 0.01, (ctx_len, D))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (ctx_len * D)), (ctx_len * D, H))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [token_emb, pos_emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute positional embeddings added to token embeddings per position? We'll do it in batch.
    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward: build concatenated embeddings (B, 16*D)
            # token_emb[xb] -> (B, 16, D), add pos_emb (16, D) -> (B, 16, D), reshape to (B, 16*D)
            emb = token_emb[xb] + pos_emb[None, :, :]   # (B, 16, D)
            concat = emb.reshape(B, -1)                 # (B, 16*D)

            # Hidden layer
            hidden_pre = concat @ W1 + b1               # (B, H)
            hidden = np.maximum(hidden_pre, 0)          # ReLU

            # Output logits
            logits = hidden @ W2 + b2                   # (B, C)

            # Cross-entropy loss gradient
            # Softmax + CE gradient: dlogits = softmax - one_hot
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B                         # (B, C)

            # Backprop
            dW2 = hidden.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dhidden = dlogits @ W2.T                    # (B, H)
            dhidden[hidden_pre <= 0] = 0.0              # ReLU gradient
            dW1 = concat.T @ dhidden + L2 * W1
            db1 = dhidden.sum(axis=0)
            dconcat = dhidden @ W1.T                    # (B, 16*D)

            # Gradient w.r.t embeddings
            demb = dconcat.reshape(B, ctx_len, D)       # (B, 16, D)
            # token_emb gradient: scatter-add over batch and positions
            dtoken_emb = np.zeros_like(token_emb)
            # Use np.add.at for scatter add
            np.add.at(dtoken_emb, xb, demb)
            dtoken_emb += L2 * token_emb
            # pos_emb gradient: sum over batch
            dpos_emb = demb.sum(axis=0) + L2 * pos_emb

            grads = [dtoken_emb, dpos_emb, dW1, db1, dW2, db2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights for inference
    # Magic: 0x454D424C ('L B M E' little-endian)
    magic = 0x454D424C
    header = struct.pack("<6i", magic, ctx_len, D, H, C, 0)  # last 0 reserved
    # Order: token_emb (256*D), pos_emb (ctx_len*D), W1 (ctx_len*D * H), b1 (H), W2 (H*C), b2 (C)
    body = (
        token_emb.astype("<f4").tobytes() +
        pos_emb.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: one byte class index per record. */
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 24 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int ctx_len = hd[1];
    int D = hd[2];
    int H = hd[3];
    int C = hd[4];
    if (ctx_len != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }

    // Expected floats count
    long expected_floats = 256L*D + ctx_len*D + (long)ctx_len*D*H + H + (long)H*C + C;
    if (nw != 24 + 4*expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(wbuf + 24);
    const float *token_emb = p; p += 256*D;
    const float *pos_emb   = p; p += ctx_len*D;
    const float *W1        = p; p += (long)ctx_len*D*H;
    const float *b1        = p; p += H;
    const float *W2        = p; p += (long)H*C;
    const float *b2        = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * ctx_len * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != ctx_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, ctx_len); return 3; }

        // Build concatenated embeddings
        for (int j = 0; j < ctx_len; j++) {
            const float *te = token_emb + xi[j] * D;
            const float *pe = pos_emb   + j * D;
            float *out = concat + j * D;
            for (int d = 0; d < D; d++) out[d] = te[d] + pe[d];
        }

        // Hidden layer: ReLU(concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < ctx_len*D; idx++) sum += concat[idx] * W1[(long)idx * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output logits
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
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