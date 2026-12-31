```hypothesis
Family: label-embmlp (position-wise embedding MLP). Learns a distinct embedding for each byte at each of the 16 context positions, then a small ReLU MLP. This captures position-specific n-gram statistics and generalizes better than fixed n-grams like Kneser-Ney. If dev accuracy stays below 0.5157, the task likely requires longer context or more sophisticated sequence modeling.
```
```python
"""label-embmlp: position-wise embedding MLP for next-character prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Tunes embedding dim E and hidden size H on last 20% of train.in (file order),
then retrains on full train. Exports weights as float32 binary:
magic 0x454D424C, d=16, E, H, C=65; embeddings[16][256][E]; if H>0: W1[16*E][H], b1[H], W2[H][C], b2[C]; else: W[16*E][C], b[C]."""
import json, math, struct, sys, hashlib

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100

# Hyperparameter grid to search on tuning split
CONFIGS = [
    {"E": 16, "H": 0},
    {"E": 16, "H": 64},
    {"E": 32, "H": 0},
    {"E": 32, "H": 64},
    {"E": 32, "H": 128},
    {"E": 64, "H": 0},
    {"E": 64, "H": 64},
    {"E": 64, "H": 128},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def split_data(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_n = int(n * tune_frac)
    # last 20% in file order
    X_train, X_tune = X[:-tune_n], X[-tune_n:]
    y_train, y_tune = y[:-tune_n], y[-tune_n:]
    return X_train, y_train, X_tune, y_tune

def init_params(d, E, H, C, rng):
    # embeddings: 16 * 256 * E
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / E)).astype(np.float32)
    if H:
        W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        return [emb, W1, b1, W2, b2]
    else:
        W = (rng.uniform(-1, 1, (d * E, C)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
        b = np.zeros(C, np.float32)
        return [emb, W, b]

def forward(params, X, d, E, H, C):
    # X: (n, d) uint8
    n = X.shape[0]
    # embeddings lookup
    emb = params[0]  # (d, 256, E)
    # vectorized lookup: for each position, gather embeddings
    # result shape (n, d, E)
    emb_seq = emb[np.arange(d), X.T].transpose(1, 0, 2)  # (n, d, E)
    flat = emb_seq.reshape(n, d * E)  # (n, d*E)
    if H:
        W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
        hidden = np.maximum(flat @ W1 + b1, 0)  # ReLU
        logits = hidden @ W2 + b2
    else:
        W, b = params[1], params[2]
        logits = flat @ W + b
    return logits

def loss_grad(logits, y):
    # logits (n, C), y (n,)
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    grad = probs / n
    return grad.astype(np.float32)

def backward(params, X, grad_logits, d, E, H, C, L2):
    # X: (n, d) uint8
    n = X.shape[0]
    emb = params[0]  # (d, 256, E)
    # embeddings gradient
    # grad_logits: (n, C) or (n, H) depending on H
    if H:
        W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
        # grad_logits is dL/dlogits (n, C)
        # dL/dhidden = grad_logits @ W2.T
        grad_hidden = grad_logits @ W2.T  # (n, H)
        # ReLU derivative
        hidden_pre = (emb[np.arange(d), X.T].transpose(1,0,2).reshape(n, d*E) @ W1 + b1)
        grad_hidden *= (hidden_pre > 0).astype(np.float32)
        # gradients for W2, b2
        hidden = np.maximum(hidden_pre, 0)
        gW2 = hidden.T @ grad_logits + L2 * W2
        gb2 = grad_logits.sum(0)
        # gradients for W1, b1
        flat = emb[np.arange(d), X.T].transpose(1,0,2).reshape(n, d*E)
        gW1 = flat.T @ grad_hidden + L2 * W1
        gb1 = grad_hidden.sum(0)
        # gradients for embeddings
        # grad_hidden @ W1.T -> (n, d*E)
        grad_flat = grad_hidden @ W1.T  # (n, d*E)
        grad_emb_seq = grad_flat.reshape(n, d, E)  # (n, d, E)
        # scatter add to embeddings
        gemb = np.zeros_like(emb)
        np.add.at(gemb, (np.arange(d)[:,None], X.T), grad_emb_seq.transpose(1,0,2))
        return [gemb, gW1, gb1, gW2, gb2]
    else:
        W, b = params[1], params[2]
        gW = (emb[np.arange(d), X.T].transpose(1,0,2).reshape(n, d*E)).T @ grad_logits + L2 * W
        gb = grad_logits.sum(0)
        grad_flat = grad_logits @ W.T  # (n, d*E)
        grad_emb_seq = grad_flat.reshape(n, d, E)
        gemb = np.zeros_like(emb)
        np.add.at(gemb, (np.arange(d)[:,None], X.T), grad_emb_seq.transpose(1,0,2))
        return [gemb, gW, gb]

def adam_step(params, grads, state, t, lr):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def accuracy(params, X, y, d, E, H, C):
    logits = forward(params, X, d, E, H, C)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(X_train, y_train, X_val, y_val, d, E, H, C, rng, epochs, batch):
    params = init_params(d, E, H, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X_train.shape[0]
    t = 0
    best_val = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X_train[idx], y_train[idx]
            logits = forward(params, xb, d, E, H, C)
            grad_logits = loss_grad(logits, yb)
            grads = backward(params, xb, grad_logits, d, E, H, C, L2)
            t += 1
            adam_step(params, grads, state, t, LR)
        val_acc = accuracy(params, X_val, y_val, d, E, H, C)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val

def pack_weights(params, d, E, H, C):
    # magic, d, E, H, C
    header = struct.pack("<5i", 0x454D424C, d, E, H, C)
    emb = params[0].astype("<f4")
    out = header + emb.tobytes()
    if H:
        W1, b1, W2, b2 = params[1], params[2], params[3], params[4]
        out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    else:
        W, b = params[1], params[2]
        out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # split for tuning
    X_train, y_train, X_tune, y_tune = split_data(X, y, 0.2)

    # hyperparameter search
    best_cfg = None
    best_val_acc = -1.0
    best_params = None
    base_rng = np.random.default_rng(SEED)
    for i, cfg in enumerate(CONFIGS):
        E, H = cfg["E"], cfg["H"]
        # deterministic seed per config
        cfg_seed = int.from_bytes(hashlib.sha256(f"{SEED}:{E}:{H}".encode()).digest()[:8], "little")
        rng = np.random.default_rng(cfg_seed)
        # train for a few epochs on tuning split
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / X_train.shape[0]))
        params, val_acc = train_model(X_train, y_train, X_tune, y_tune, d, E, H, C, rng, epochs, BATCH)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_cfg = cfg
            best_params = params
        print(f"Config E={E} H={H}: val_acc={val_acc:.4f}", file=sys.stderr)

    print(f"Best config: E={best_cfg['E']} H={best_cfg['H']} val_acc={best_val_acc:.4f}", file=sys.stderr)

    # retrain on full data with best config
    E, H = best_cfg["E"], best_cfg["H"]
    full_seed = int.from_bytes(hashlib.sha256(f"{SEED}:full:{E}:{H}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(full_seed)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / X.shape[0]))
    final_params, _ = train_model(X, y, X, y, d, E, H, C, rng, epochs, BATCH)

    # write weights
    weights = pack_weights(final_params, d, E, H, C)
    open(sys.argv[4], "wb").write(weights)

if __name__ == "__main__":
    main()
```
```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x454D424C, d, E, H, C (int32 each).
 * Then embeddings[d][256][E] (float32, row-major).
 * If H>0: W1[d*E][H], b1[H], W2[H][C], b2[C] (float32).
 * Else: W[d*E][C], b[C] (float32). */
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
    if (d != 16 || C != 65 || E <= 0 || H < 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t emb_size = (size_t)d * 256 * E;
    size_t param_size;
    if (H) {
        param_size = (size_t)d * E * H + H + (size_t)H * C + C;
    } else {
        param_size = (size_t)d * E * C + C;
    }
    long expected = 20 + 4L * (emb_size + param_size);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + emb_size;
    const float *b1 = W1 + (H ? (size_t)d * E * H : 0);
    const float *W2 = b1 + (H ? H : 0);
    const float *b2 = W2 + (H ? (size_t)H * C : 0);
    const float *W = W1;
    const float *b = b1;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *flat = malloc(sizeof(float) * d * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((size_t)j * 256 + xi[j]) * E;
            memcpy(flat + j * E, e, E * sizeof(float));
        }

        if (H) {
            // hidden = ReLU(flat @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int f = 0; f < d * E; f++) sum += flat[f] * W1[(size_t)f * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // logits = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = flat @ W + b
            for (int c = 0; c < C; c++) {
                float sum = b[c];
                for (int f = 0; f < d * E; f++) sum += flat[f] * W[(size_t)f * C + c];
                logits[c] = sum;
            }
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(flat); free(hidden); free(logits);
    if (x) free(x);
    return 0;
}
```