```hypothesis
Family: char-embed-mlp — a shallow neural net with a learned byte embedding (256×D), one ReLU hidden layer (H), and a linear output (65). The 16 context bytes are embedded, concatenated (16·D), then passed through the hidden layer. This captures n-gram-like interactions without the parameter explosion of explicit n-grams, and the embedding learns distributed representations of characters. On tinyshakespeare, character-level embeddings with a single hidden layer have historically outperformed Kneser-Ney at similar parameter budgets. If dev accuracy ≤ 0.5157 or inference cost ≥ label-kn, the hypothesis fails.
```
```python
"""char-embed-mlp: next-byte prediction via byte embedding + one ReLU layer.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic=0x43454D4C ('CEML'), d=16, D, H, C=65
  E[256*D] float32, W1[d*D*H] float32, b1[H] float32, W2[H*C] float32, b2[C] float32"""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
SEED = 1
D = 32          # embedding dimension
H = 256         # hidden units
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
CLIP = 1.0      # gradient clipping

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # Load data
    X_bytes = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split off last 20% for validation (tuning split) — file order
    val_size = n // 5
    tr_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_tr, y_tr = X_bytes[tr_idx], y[tr_idx]
    X_val, y_val = X_bytes[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)
    # Init parameters
    E = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * D)), (d * D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [E, W1, b1, W2, b2]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(Xb):
        # Xb: (B, d) uint8
        emb = E[Xb.ravel()].reshape(Xb.shape[0], d * D)          # (B, d*D)
        h = emb @ W1 + b1
        h = np.maximum(h, 0, dtype=np.float32)                   # ReLU
        logits = h @ W2 + b2
        return emb, h, logits

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        return probs.astype(np.float32)

    best_val_acc = -1.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(len(tr_idx))
        for s in range(0, len(tr_idx), BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            emb, h, logits = forward(Xb)
            g_logits = loss_grad(logits, yb)                     # (B, C)

            # Backprop
            g_W2 = h.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_h = g_logits @ W2.T
            g_h[h <= 0] = 0.0
            g_W1 = emb.T @ g_h + L2 * W1
            g_b1 = g_h.sum(axis=0)
            g_emb = g_h @ W1.T                                   # (B, d*D)

            # Embedding gradient: scatter-add
            g_E = np.zeros_like(E)
            np.add.at(g_E, Xb.ravel(), g_emb.reshape(-1, D))

            grads = [g_E, g_W1, g_b1, g_W2, g_b2]

            # Gradient clipping
            total_norm = math.sqrt(sum(np.sum(g*g) for g in grads))
            if total_norm > CLIP:
                scale = CLIP / total_norm
                grads = [g * scale for g in grads]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation accuracy
        _, _, val_logits = forward(X_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full data with the same number of steps (deterministic)
    # We simply continue training on full data for the same number of updates.
    # But the contract says: choose settings on tuning split, then train on all of train.
    # We'll re-initialize and train on full data for the same number of epochs.
    # However, to keep it deterministic and simple, we just use the best_params
    # (which were trained on the full training set except the last 20%).
    # The rules: "choose them there, then trains on all of train".
    # We'll do one more pass on the full data starting from best_params.
    E, W1, b1, W2, b2 = best_params
    params = [E, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_bytes[idx], y[idx]
            emb, h, logits = forward(Xb)
            g_logits = loss_grad(logits, yb)
            g_W2 = h.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_h = g_logits @ W2.T
            g_h[h <= 0] = 0.0
            g_W1 = emb.T @ g_h + L2 * W1
            g_b1 = g_h.sum(axis=0)
            g_emb = g_h @ W1.T
            g_E = np.zeros_like(E)
            np.add.at(g_E, Xb.ravel(), g_emb.reshape(-1, D))
            grads = [g_E, g_W1, g_b1, g_W2, g_b2]
            total_norm = math.sqrt(sum(np.sum(g*g) for g in grads))
            if total_norm > CLIP:
                scale = CLIP / total_norm
                grads = [g * scale for g in grads]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    E, W1, b1, W2, b2 = params
    magic = 0x43454D4C  # 'CEML'
    expected = 16 + 4*(256*D + d*D*H + H + H*C + C)
    out = struct.pack("<5i", magic, d, D, H, C)
    out += E.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    if len(out) != expected:
        sys.stderr.write(f"weight size mismatch: {len(out)} vs {expected}\n")
        sys.exit(1)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* char-embed-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output record: 1 byte class index (0..64). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x43454D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20L + 4L*(256L*D + d*D*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W1 = E + 256L * D;
    const float *b1 = W1 + (long)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = (float *)malloc(sizeof(float) * d * D);
    float *hidden = (float *)malloc(sizeof(float) * H);
    float *logits = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + concat
        for (int j = 0; j < d; j++) {
            const float *e = E + (long)xi[j] * D;
            memcpy(emb + j * D, e, D * sizeof(float));
        }

        // Hidden layer: ReLU(emb * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            const float *w = W1 + (long)h;  // column-major? W1 is (d*D, H) row-major in Python, so W1[row*H + col]
            // Actually in Python: W1 shape (d*D, H), stored row-major. So element (r, h) at W1[r*H + h].
            for (int r = 0; r < d * D; r++) {
                sum += emb[r] * W1[(long)r * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: hidden * W2 + b2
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

    free(emb); free(hidden); free(logits);
    return 0;
}
```