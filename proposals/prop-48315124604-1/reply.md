```hypothesis
Family: label-conv1d — a tiny 1D convolutional net over learned byte embeddings.
Why: Character-level language modeling benefits from local n-gram features of varying lengths.
     Convolutions capture these n-grams naturally; max-pooling selects the most predictive
     patterns regardless of exact position. Learned embeddings generalize better than
     count-based smoothing (Kneser-Ney). The model is ~60 KB and inference is mostly
     dot products (fast C implementation).
Failure signal: If dev accuracy < 0.45, the capacity or training regime is insufficient
     to surpass strong n-gram baselines.
```

```python
"""label-conv1d: 1D CNN over byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: Embed(256,E) -> Conv1d(E,Cout,K) -> GlobalMaxPool -> Linear(Cout,H) -> ReLU -> Linear(H,65)
Exported as flat float32 arrays: magic, d, E, K, Cout, H, C; then embed, W_conv, b_conv, W1, b1, W2, b2."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
E = 16          # embedding dim
K = 3           # kernel size
COUT = 64       # conv output channels
H = 64          # hidden size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of CE wrt logits: (P - one_hot) / N"""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def forward(embed, W_conv, b_conv, W1, b1, W2, b2, X):
    """X: (N, d) uint8. Returns logits (N, C)."""
    N, d = X.shape
    # Embed: (N, d, E)
    X_emb = embed[X]  # (N, d, E)
    # Conv1d: (N, d-K+1, COUT)
    conv_out = np.zeros((N, d - K + 1, COUT), dtype=np.float32)
    for i in range(d - K + 1):
        window = X_emb[:, i:i+K].reshape(N, -1)  # (N, K*E)
        conv_out[:, i] = window @ W_conv.T + b_conv  # (N, COUT)
    # GlobalMaxPool: (N, COUT)
    pooled = conv_out.max(axis=1)
    # Dense1 + ReLU
    h = np.maximum(pooled @ W1.T + b1, 0)
    # Dense2
    logits = h @ W2.T + b2
    return logits

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16

    n = len(X)
    # Split: last 20% for tuning
    split = int(n * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_conv = (rng.uniform(-1, 1, (COUT, K * E)) * math.sqrt(6.0 / (K * E))).astype(np.float32)
    b_conv = np.zeros(COUT, np.float32)
    W1 = (rng.uniform(-1, 1, (H, COUT)) * math.sqrt(6.0 / COUT)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [embed, W_conv, b_conv, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def compute_loss_acc(Xb, yb):
        logits = forward(embed, W_conv, b_conv, W1, b1, W2, b2, Xb)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits, dtype=np.float32)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(yb)), yb] + 1e-12).mean()
        acc = (probs.argmax(axis=1) == yb).mean()
        return loss, acc

    # Tuning: train on train split, evaluate on val split
    best_val_acc = -1
    best_params = None
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]

            # Forward
            X_emb = embed[Xb]  # (B, d, E)
            B = len(Xb)
            conv_out = np.zeros((B, d - K + 1, COUT), dtype=np.float32)
            for i in range(d - K + 1):
                window = X_emb[:, i:i+K].reshape(B, -1)
                conv_out[:, i] = window @ W_conv.T + b_conv
            pooled = conv_out.max(axis=1)
            h_pre = pooled @ W1.T + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2.T + b2

            # Gradients
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            g_W2 = g_logits.T @ h + L2 * W2
            g_b2 = g_logits.sum(axis=0)

            g_h = g_logits @ W2  # (B, H)
            g_h_pre = g_h * (h_pre > 0)

            g_W1 = g_h_pre.T @ pooled + L2 * W1
            g_b1 = g_h_pre.sum(axis=0)

            g_pooled = g_h_pre @ W1  # (B, COUT)

            # MaxPool gradient: route to max positions
            g_conv = np.zeros_like(conv_out)
            max_pos = conv_out.argmax(axis=1)  # (B, COUT)
            for c in range(COUT):
                g_conv[np.arange(B), max_pos[:, c], c] = g_pooled[:, c]

            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            g_embed = np.zeros_like(embed)

            for i in range(d - K + 1):
                window = X_emb[:, i:i+K].reshape(B, -1)  # (B, K*E)
                g_W_conv += g_conv[:, i].T @ window + L2 * W_conv
                g_b_conv += g_conv[:, i].sum(axis=0)
                g_window = g_conv[:, i] @ W_conv  # (B, K*E)
                g_window = g_window.reshape(B, K, E)
                # Accumulate to embed
                for ki in range(K):
                    pos = Xb[:, i + ki]  # (B,)
                    np.add.at(g_embed, pos, g_window[:, ki])

            grads = [g_embed, g_W_conv, g_b_conv, g_W1, g_b1, g_W2, g_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validate
        val_loss, val_acc = compute_loss_acc(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full data with best config (just a few epochs)
    embed, W_conv, b_conv, W1, b1, W2, b2 = best_params
    params = [embed, W_conv, b_conv, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(min(5, math.ceil(SAMPLES / n))):  # few epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]

            X_emb = embed[Xb]
            B = len(Xb)
            conv_out = np.zeros((B, d - K + 1, COUT), dtype=np.float32)
            for i in range(d - K + 1):
                window = X_emb[:, i:i+K].reshape(B, -1)
                conv_out[:, i] = window @ W_conv.T + b_conv
            pooled = conv_out.max(axis=1)
            h_pre = pooled @ W1.T + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2.T + b2

            g_logits = softmax_cross_entropy_grad(logits, yb)

            g_W2 = g_logits.T @ h + L2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_h = g_logits @ W2
            g_h_pre = g_h * (h_pre > 0)
            g_W1 = g_h_pre.T @ pooled + L2 * W1
            g_b1 = g_h_pre.sum(axis=0)
            g_pooled = g_h_pre @ W1

            g_conv = np.zeros_like(conv_out)
            max_pos = conv_out.argmax(axis=1)
            for c in range(COUT):
                g_conv[np.arange(B), max_pos[:, c], c] = g_pooled[:, c]

            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            g_embed = np.zeros_like(embed)

            for i in range(d - K + 1):
                window = X_emb[:, i:i+K].reshape(B, -1)
                g_W_conv += g_conv[:, i].T @ window + L2 * W_conv
                g_b_conv += g_conv[:, i].sum(axis=0)
                g_window = g_conv[:, i] @ W_conv
                g_window = g_window.reshape(B, K, E)
                for ki in range(K):
                    pos = Xb[:, i + ki]
                    np.add.at(g_embed, pos, g_window[:, ki])

            grads = [g_embed, g_W_conv, g_b_conv, g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x434E5631 ("CNV1")
    magic = 0x434E5631
    header = struct.pack("<7i", magic, d, E, K, COUT, H, C)
    out = header
    out += embed.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 16 bytes per record. Output: 1 byte (class index 0..64). */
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
    if (nw < 28 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], COUT = hd[4], H = hd[5], C = hd[6];
    if (d != 16 || C != 65 || E <= 0 || K <= 0 || COUT <= 0 || H <= 0) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 28L + 4L * (256L * E + COUT * K * E + COUT + H * COUT + H + C * H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 7);
    const float *embed = p; p += 256 * E;
    const float *W_conv = p; p += COUT * K * E;
    const float *b_conv = p; p += COUT;
    const float *W1 = p; p += H * COUT;
    const float *b1 = p; p += H;
    const float *W2 = p; p += C * H;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers (stack-allocated max sizes)
    float emb_buf[16][16];          // d=16, E=16 max
    float conv_buf[14][64];         // d-K+1=14, COUT=64 max
    float pooled[64];
    float hidden[64];
    float logits[65];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = embed + xi[j] * E;
            for (int e_idx = 0; e_idx < E; e_idx++) emb_buf[j][e_idx] = e[e_idx];
        }

        // Conv1d
        int conv_len = d - K + 1;
        for (int c = 0; c < COUT; c++) {
            const float *wc = W_conv + c * K * E;
            for (int p = 0; p < conv_len; p++) {
                float sum = b_conv[c];
                for (int ki = 0; ki < K; ki++) {
                    const float *w = wc + ki * E;
                    const float *e = emb_buf[p + ki];
                    for (int e_idx = 0; e_idx < E; e_idx++) sum += w[e_idx] * e[e_idx];
                }
                conv_buf[p][c] = sum;
            }
        }

        // GlobalMaxPool
        for (int c = 0; c < COUT; c++) {
            float m = conv_buf[0][c];
            for (int p = 1; p < conv_len; p++) if (conv_buf[p][c] > m) m = conv_buf[p][c];
            pooled[c] = m;
        }

        // Dense1 + ReLU
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            const float *w = W1 + h * COUT;
            for (int c = 0; c < COUT; c++) sum += w[c] * pooled[c];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Dense2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            const float *w = W2 + c * H;
            for (int h = 0; h < H; h++) sum += w[h] * hidden[h];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```