```hypothesis
We propose a factorized embedding model (label-embed) that learns a dense embedding for each of the 256 possible values of each of the 14 features, then concatenates them and applies a small MLP (or linear layer). This reduces the input dimension compared to one-hot encoding, captures feature interactions through the hidden layer, and is fast at inference (just table lookups and a few matrix multiplies). It should beat label-linear (0.8524) because it can model non-linear interactions and learns representations for categorical values. If it does not beat label-linear, it would show that the extra capacity is not needed or that the embedding dimension is too small.
```

```python
"""label-embed: factorized embedding + optional MLP for tabular classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x454D4244, d, D, H, C; then float32 arrays:
emb[d,256,D], (if H>0: W1[d*D,H], b1[H], W2[H,C], b2[C] else: W[d*D,C], b[C]).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning
GRID_D = [4, 8, 16]
GRID_H = [0, 16, 32]
SEED = 1
LR = 0.01
BATCH = 64
EPOCHS_TUNE = 15
EPOCHS_FULL = 40
L2 = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, D, H, C, rng):
    # embeddings: [d, 256, D]
    emb = rng.uniform(-0.1, 0.1, (d, 256, D)).astype(np.float32)
    if H > 0:
        W1 = rng.uniform(-0.1, 0.1, (d * D, H)).astype(np.float32) * math.sqrt(2.0 / (d * D))
        b1 = np.zeros(H, np.float32)
        W2 = rng.uniform(-0.1, 0.1, (H, C)).astype(np.float32) * math.sqrt(2.0 / H)
        b2 = np.zeros(C, np.float32)
        return [emb, W1, b1, W2, b2]
    else:
        W = rng.uniform(-0.1, 0.1, (d * D, C)).astype(np.float32) * math.sqrt(2.0 / (d * D))
        b = np.zeros(C, np.float32)
        return [emb, W, b]

def forward(params, X, H):
    emb = params[0]
    d, _, D = emb.shape
    n = X.shape[0]
    # gather embeddings: [n, d, D]
    e = emb[:, X]  # shape [d, n, D] -> transpose
    e = np.transpose(e, (1, 0, 2))
    # concatenate: [n, d*D]
    cat = e.reshape(n, d * D)
    if H > 0:
        W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
        hidden = np.maximum(cat @ W1 + b1, 0)  # ReLU
        logits = hidden @ W2 + b2
    else:
        W, b = params[1], params[2]
        logits = cat @ W + b
    return logits, cat

def loss_grad(params, X, y, H, L2):
    n = X.shape[0]
    logits, cat = forward(params, X, H)
    # softmax cross-entropy
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    grad_logits = probs / n
    # gradients
    if H > 0:
        W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
        # grad for W2, b2
        hidden = np.maximum(cat @ W1 + b1, 0)
        grad_W2 = hidden.T @ grad_logits + L2 * W2
        grad_b2 = grad_logits.sum(0)
        # grad hidden
        grad_hidden = grad_logits @ W2.T
        grad_hidden[hidden == 0] = 0  # ReLU derivative
        # grad for W1, b1
        grad_W1 = cat.T @ grad_hidden + L2 * W1
        grad_b1 = grad_hidden.sum(0)
        # grad for embeddings
        grad_cat = grad_hidden @ W1.T  # [n, d*D]
        grad_emb = np.zeros_like(params[0])
        d, _, D = params[0].shape
        grad_cat_reshaped = grad_cat.reshape(n, d, D)
        for j in range(d):
            idx = X[:, j]
            np.add.at(grad_emb[j], idx, grad_cat_reshaped[:, j])
        grad_emb += L2 * params[0]
        return [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
    else:
        W, b = params[1], params[2]
        grad_W = cat.T @ grad_logits + L2 * W
        grad_b = grad_logits.sum(0)
        grad_cat = grad_logits @ W.T  # [n, d*D]
        grad_emb = np.zeros_like(params[0])
        d, _, D = params[0].shape
        grad_cat_reshaped = grad_cat.reshape(n, d, D)
        for j in range(d):
            idx = X[:, j]
            np.add.at(grad_emb[j], idx, grad_cat_reshaped[:, j])
        grad_emb += L2 * params[0]
        return [grad_emb, grad_W, grad_b]

def accuracy(params, X, y, H):
    logits, _ = forward(params, X, H)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_loop(params, X, y, H, epochs, rng):
    n = X.shape[0]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            grads = loss_grad(params, xb, yb, H, L2)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * g
                v *= beta2; v += (1 - beta2) * g * g
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_D = None
    best_H = None

    for D in GRID_D:
        for H in GRID_H:
            params = init_params(d, D, H, C, rng)
            # train on tuning train split
            train_rng = np.random.default_rng(SEED + D * 100 + H)
            train_loop(params, X_train, y_train, H, EPOCHS_TUNE, train_rng)
            acc = accuracy(params, X_tune, y_tune, H)
            if acc > best_acc:
                best_acc = acc
                best_params = [p.copy() for p in params]
                best_D = D
                best_H = H
            print(f"D={D}, H={H}, tune_acc={acc:.4f}")

    print(f"Best: D={best_D}, H={best_H}, acc={best_acc:.4f}")
    # retrain on full data
    params = init_params(d, best_D, best_H, C, rng)
    # copy best initialization? Actually we should retrain from scratch with best hyperparameters.
    # But we can also continue training from best_params? The rule: choose settings on tuning, then train on all of train.
    # We'll retrain from scratch on full data.
    full_rng = np.random.default_rng(SEED + 1000)
    train_loop(params, X, y, best_H, EPOCHS_FULL, full_rng)

    # write weights.bin
    emb = params[0]
    out = struct.pack("<4i", 0x454D4244, d, best_D, best_H, C)
    out += emb.astype("<f4").tobytes()
    if best_H > 0:
        W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
        out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    else:
        W, b = params[1], params[2]
        out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index.
 * Weights format: magic 0x454D4244, d, D, H, C; then float32 arrays:
 *   emb[d][256][D], (if H>0: W1[d*D][H], b1[H], W2[H][C], b2[C] else: W[d*D][C], b[C]).
 * All little-endian. */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d <= 0 || D <= 0 || C <= 0 || C > 256 || H < 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long emb_size = (long)d * 256 * D;
    long expected;
    if (H > 0) {
        expected = 20 + 4 * (emb_size + (long)d * D * H + H + (long)H * C + C);
    } else {
        expected = 20 + 4 * (emb_size + (long)d * D * C + C);
    }
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1, *b1, *W2, *b2, *W, *b;
    if (H > 0) {
        W1 = emb + emb_size;
        b1 = W1 + (long)d * D * H;
        W2 = b1 + H;
        b2 = W2 + (long)H * C;
    } else {
        W = emb + emb_size;
        b = W + (long)d * D * C;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *cat = malloc(sizeof(float) * d * D);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            memcpy(cat + j * D, e, D * sizeof(float));
        }
        if (H > 0) {
            // hidden layer: ReLU(cat @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int idx = 0; idx < d * D; idx++) sum += cat[idx] * W1[(long)idx * H + h];
                hidden[h] = sum > 0 ? sum : 0;
            }
            // output layer
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            // linear
            for (int c = 0; c < C; c++) {
                float sum = b[c];
                for (int idx = 0; idx < d * D; idx++) sum += cat[idx] * W[(long)idx * C + c];
                logits[c] = sum;
            }
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```