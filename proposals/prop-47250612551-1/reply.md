```hypothesis
The "label-embedmlp" family uses a learned character embedding (size E) for each of the 16 context positions, concatenates them, and passes through a single ReLU hidden layer (size H) to predict the next character. Embeddings share statistical strength across the 256 byte values, enabling better generalization than one-hot linear models, while the hidden layer captures non-linear interactions across positions. Hyperparameters (E, H) are chosen on the tuning split (last 20% of train) and the model is retrained on all data. If dev accuracy does not exceed 0.5157 (label-kn), the embedding approach fails to capture sufficient context structure.
```

```python
"""label-embedmlp: character embedding + one hidden ReLU layer for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Grid-searches E in [8,16,32], H in [32,64,128] on tuning split (last 20%), then trains on all train."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS_CAP = 1, 3e-3, 1e-4, 64, 600000, 100
EMBED_CHOICES = [8, 16, 32]
HIDDEN_CHOICES = [32, 64, 128]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, E, H, seed, epochs, batch, lr, l2, C):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    # embedding matrix: 256 x E
    Emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    # W1: (d*E) x H
    W1 = (rng.uniform(-1, 1, (d*E, H)) * math.sqrt(6.0 / (d*E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: H x C
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [Emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            # forward
            # embeddings: (batch, d, E) -> (batch, d*E)
            emb = Emb[xb].reshape(len(idx), -1)
            h = np.maximum(emb @ W1 + b1, 0)
            logits = h @ W2 + b2
            # softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grads_out = (probs / len(yb)).astype(np.float32)
            # backprop
            g_W2 = h.T @ grads_out + l2 * W2
            g_b2 = grads_out.sum(0)
            g_h = grads_out @ W2.T * (h > 0)
            g_W1 = emb.T @ g_h + l2 * W1
            g_b1 = g_h.sum(0)
            # embedding gradient
            g_emb = g_h @ W1.T  # (batch, d*E)
            g_emb = g_emb.reshape(len(idx), d, E)
            g_Emb = np.zeros_like(Emb)
            np.add.at(g_Emb, xb, g_emb)
            g_Emb += l2 * Emb
            grads = [g_Emb, g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params

def accuracy(X, y, params, C):
    Emb, W1, b1, W2, b2 = params
    n, d = X.shape
    emb = Emb[X].reshape(n, -1)
    h = np.maximum(emb @ W1 + b1, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n_all = len(X_all)
    split = int(0.8 * n_all)
    X_train, y_train = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]
    n_train = len(X_train)
    epochs = min(MAX_EPOCHS_CAP, math.ceil(SAMPLES / n_train))
    best_acc, best_params, best_E, best_H = -1, None, None, None
    for E in EMBED_CHOICES:
        for H in HIDDEN_CHOICES:
            params = train_model(X_train, y_train, E, H, SEED, epochs, BATCH, LR, L2, C)
            acc = accuracy(X_val, y_val, params, C)
            if acc > best_acc:
                best_acc, best_params, best_E, best_H = acc, params, E, H
    # retrain on all data
    n_all = len(X_all)
    epochs = min(MAX_EPOCHS_CAP, math.ceil(SAMPLES / n_all))
    Emb, W1, b1, W2, b2 = train_model(X_all, y_all, best_E, best_H, SEED, epochs, BATCH, LR, L2, C)
    # write weights: magic, d, E, H, C; then matrices in order: Emb, W1, b1, W2, b2 (all float32 little-endian)
    magic = 0x454D4244  # 'EMBD'
    header = struct.pack("<5i", magic, d, best_E, best_H, C)
    out = header + Emb.astype("<f4").tobytes() + W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: int32 magic(0x454D4244), d, E, H, C; then float32 Emb[256*E], W1[d*E*H], b1[H], W2[H*C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E < 1 || H < 1) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 20L + 4L * (256L * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *Emb = (const float *)(hd + 5);
    const float *W1 = Emb + 256L * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *output = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = Emb + (long)xi[j] * E;
            memcpy(emb_concat + j * E, e, sizeof(float) * E);
        }
        // hidden layer: ReLU(emb_concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * E; k++) sum += emb_concat[k] * W1[(long)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            output[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (output[c] > output[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```