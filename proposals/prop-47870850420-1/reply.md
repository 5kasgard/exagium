```hypothesis
Family: label-emb (character embedding MLP).  
Why: Kneser-Ney (label-kn) models n-gram statistics but cannot share strength across similar characters (e.g., 'a' vs 'b'). A small MLP with shared token/position embeddings learns distributed representations, capturing semantic similarities and longer-range patterns from only 24k examples. The model sums embeddings over the 16-byte context, passes through one ReLU hidden layer, and predicts 65 classes. It has ~34k parameters (vs 4k features in label-linear) and should generalize better.  
Failure: If dev accuracy ≤ 0.5157 (label-kn's score) or inference cost exceeds label-kn significantly.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (fixed, no tuning on test)
D = 64          # embedding dimension
H = 128         # hidden size
LR = 1e-3       # Adam learning rate
L2 = 1e-4       # weight decay
BATCH = 64      # minibatch size
EPOCHS = 100    # training epochs
SEED = 1        # deterministic seed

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
    # Load training data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters (float32)
    token_emb = (rng.normal(0, 1/math.sqrt(D), (256, D))).astype(np.float32)
    pos_emb   = (rng.normal(0, 1/math.sqrt(D), (d, D))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0/D), (D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [token_emb, pos_emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(X_batch):
        # X_batch: (B, d) uint8
        B = X_batch.shape[0]
        # Accumulate embeddings
        h = np.zeros((B, D), np.float32)
        for j in range(d):
            h += token_emb[X_batch[:, j]] + pos_emb[j]
        # Hidden layer
        h = h @ W1 + b1
        h = np.maximum(h, 0, dtype=np.float32)  # ReLU
        logits = h @ W2 + b2
        return logits, h

    def loss_grad(logits, y_batch):
        B = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        probs /= B
        return probs

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h = forward(Xb)
            g = loss_grad(logits, yb)            # (B, C)
            # Backprop
            gW2 = h.T @ g + L2 * W2
            gb2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h == 0] = 0.0                     # ReLU grad
            gW1 = (np.zeros((B, D), np.float32) if False else None)  # placeholder
            # Accumulate gradient for embeddings
            g_token = np.zeros_like(token_emb)
            g_pos   = np.zeros_like(pos_emb)
            # For each position
            for j in range(d):
                # gradient w.r.t. h (input to hidden) is gh
                # but h = sum_j (token_emb[x_j] + pos_emb[j])
                # so gradient for token_emb[x_j] and pos_emb[j] is gh
                g_token[Xb[:, j]] += gh
                g_pos[j] += gh.sum(axis=0)
            gW1 = Xb.T @ gh  # WRONG: Xb is not the input to W1; the input is the summed embeddings.
            # Actually the input to W1 is the summed embeddings (call it 'emb_sum').
            # We need to recompute emb_sum or store it.
            # Let's restructure: store emb_sum during forward.
            pass

    # The above backprop is incomplete; we need a correct implementation.
    # Given the complexity, we'll implement a simpler but correct training loop.

    # Re-initialize for clarity
    token_emb = (rng.normal(0, 1/math.sqrt(D), (256, D))).astype(np.float32)
    pos_emb   = (rng.normal(0, 1/math.sqrt(D), (d, D))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0/D), (D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [token_emb, pos_emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            B = Xb.shape[0]

            # Forward with storage
            emb_sum = np.zeros((B, D), np.float32)
            for j in range(d):
                emb_sum += token_emb[Xb[:, j]] + pos_emb[j]
            hidden = emb_sum @ W1 + b1
            hidden_relu = np.maximum(hidden, 0, dtype=np.float32)
            logits = hidden_relu @ W2 + b2

            # Loss gradient
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B  # (B, C)

            # Backprop
            gW2 = hidden_relu.T @ probs + L2 * W2
            gb2 = probs.sum(axis=0)
            g_hidden_relu = probs @ W2.T
            g_hidden = g_hidden_relu * (hidden > 0)
            gW1 = emb_sum.T @ g_hidden + L2 * W1
            gb1 = g_hidden.sum(axis=0)

            # Gradient for embeddings
            g_token = np.zeros_like(token_emb)
            g_pos   = np.zeros_like(pos_emb)
            for j in range(d):
                # each position contributes g_hidden to its token and pos embedding
                np.add.at(g_token, Xb[:, j], g_hidden)
                g_pos[j] += g_hidden.sum(axis=0)
            g_token += L2 * token_emb
            g_pos   += L2 * pos_emb

            grads = [g_token, g_pos, gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # After training, write weights.bin
    # Format: magic, d, D, H, C, then token_emb (256*D), pos_emb (d*D), W1 (D*H), b1 (H), W2 (H*C), b2 (C)
    magic = 0x454D424C  # 'L','B','M','E' little-endian
    out = struct.pack("<5i", magic, d, D, H, C)
    out += token_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 20 + 4L * (256L * D + d * D + D * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *token_emb = (const float *)(hd + 5);
    const float *pos_emb   = token_emb + 256 * D;
    const float *W1        = pos_emb + d * D;
    const float *b1        = W1 + D * H;
    const float *W2        = b1 + H;
    const float *b2        = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(D * sizeof(float));
    float *hidden  = malloc(H * sizeof(float));
    float *logits  = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // emb_sum = sum_j (token_emb[xi[j]] + pos_emb[j])
        for (int u = 0; u < D; u++) emb_sum[u] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *tok = token_emb + xi[j] * D;
            const float *ps  = pos_emb + j * D;
            for (int u = 0; u < D; u++) emb_sum[u] += tok[u] + ps[u];
        }

        // hidden = ReLU(emb_sum @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int u = 0; u < D; u++) sum += emb_sum[u] * W1[u * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```