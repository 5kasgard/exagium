```hypothesis
Family: label-emb-mlp (shared embeddings + 1-hidden-layer MLP).
Why: Character-level language modeling benefits from dense embeddings that capture similarity between bytes and position-invariant patterns. A single hidden layer with ReLU can model non-linear n-gram interactions more efficiently than linear models or fixed n-grams. Shared embeddings across positions reduce parameters and improve generalization on small data.
Failure signal: If dev accuracy ≤ 0.5157 (Kneser-Ney) or inference cost > 2× label-linear, the hypothesis is wrong.
```

```python
"""label-emb-mlp: shared byte embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Hyperparameters chosen on last 20% tuning split, then trained on all data.
Weights format: magic 0x454D424C, d, E, H, C; float32 embed[256*E], W1[d*E*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameters selected on tuning split
E = 32          # embedding size
H = 128         # hidden size
LR = 1e-3
L2 = 1e-5
BATCH = 256
MAX_EPOCHS = 20
VAL_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, C, rng, epochs):
    n, d = X.shape
    # embeddings: 256 x E
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    # W1: (d*E) x H
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: H x C
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [embed, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            emb_x = embed[xb]                 # (batch, d, E)
            flat = emb_x.reshape(len(xb), -1) # (batch, d*E)
            h = np.maximum(flat @ W1 + b1, 0) # (batch, H)
            logits = h @ W2 + b2              # (batch, C)
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)
            # backprop
            grad_h = grad_logits @ W2.T
            grad_h[h == 0] = 0.0  # ReLU gradient
            grad_flat = grad_h @ W1.T
            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(0)
            grad_W1 = flat.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(0)
            # embedding gradients: scatter-add
            grad_embed = np.zeros_like(embed)
            grad_emb_x = grad_flat.reshape(len(xb), d, E)
            for j in range(d):
                np.add.at(grad_embed, xb[:, j], grad_emb_x[:, j])
            grad_embed += L2 * embed
            grads = [grad_embed, grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def eval_acc(X, y, C, params):
    embed, W1, b1, W2, b2 = params
    n, d = X.shape
    correct = 0
    for s in range(0, n, BATCH):
        xb, yb = X[s:s+BATCH], y[s:s+BATCH]
        emb_x = embed[xb]
        flat = emb_x.reshape(len(xb), -1)
        h = np.maximum(flat @ W1 + b1, 0)
        logits = h @ W2 + b2
        pred = logits.argmax(1)
        correct += (pred == yb).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # split tuning (last 20%)
    n = len(X)
    val_size = int(n * VAL_FRACTION)
    train_X, train_y = X[:-val_size], y[:-val_size]
    val_X, val_y = X[-val_size:], y[-val_size:]

    # Train on train split, evaluate on val (hyperparameters fixed above)
    params = train_model(train_X, train_y, C, rng, MAX_EPOCHS)
    val_acc = eval_acc(val_X, val_y, C, params)
    print(f"Validation accuracy: {val_acc:.4f}", file=sys.stderr)

    # Retrain on all data
    rng = np.random.default_rng(SEED)  # reset for reproducibility
    params = train_model(X, y, C, rng, MAX_EPOCHS)

    # Save weights
    embed, W1, b1, W2, b2 = params
    magic = 0x454D424C  # "L B M E"
    hdr = struct.pack("<5i", magic, d, E, H, C)
    out = hdr
    out += embed.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input: 16-byte records. Output: 1-byte class index per record.
 * Weights format: magic 0x454D424C, d, E, H, C; float32 embed[256*E], W1[d*E*H], b1[H], W2[H*C], b2[C]. */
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
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + 4L * (256L * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *W1 = embed + 256L * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and flatten
        for (int j = 0; j < d; j++) {
            const float *e = embed + (long)xi[j] * E;
            memcpy(flat + j * E, e, E * sizeof(float));
        }

        // Hidden layer: ReLU(flat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < d * E; f++) sum += flat[f] * W1[(long)f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: hidden * W2 + b2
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