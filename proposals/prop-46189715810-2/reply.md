```hypothesis
We propose a position-aware embedding model (family: label-emb) that learns a dense vector for each byte at each of the 16 positions, sums them, and optionally passes the result through a single ReLU hidden layer before the output layer. This captures positional interactions more efficiently than a linear one-hot model while keeping inference extremely fast (16 embedding lookups + two small matrix multiplies). We expect it to exceed label-linear's 33.75% dev accuracy, approaching GBDT's 39% at a fraction of the CPU cost. If dev accuracy stays below 34%, the family does not justify its complexity.
```

```python
"""Position-aware embedding model for fixed-size byte sequences.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Tunes embedding size E and hidden size H on last 20% of train, then retrains on all.
Exports: magic 0x454D4244, d, E, H, C; float32 embeddings[d][256][E]; if H>0: W1[E][H], b1[H], W2[H][C], b2[C] else: W[E][C], b[C]."""
import json, math, struct, sys

import numpy as np

# Fixed optimization hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Hyperparameter grid for tuning
E_VALUES = [16, 32, 64]
H_VALUES = [0, 32, 64, 128]  # 0 means linear on embeddings


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)


def forward(params, X, d, E, H, C):
    """X: (n, d) uint8 -> logits: (n, C) float32"""
    n = X.shape[0]
    emb = params['emb']  # (d, 256, E)
    # Sum embeddings for each position
    emb_sum = np.zeros((n, E), dtype=np.float32)
    for pos in range(d):
        emb_sum += emb[pos, X[:, pos]]
    if H > 0:
        W1, b1 = params['W1'], params['b1']
        W2, b2 = params['W2'], params['b2']
        hidden = np.maximum(emb_sum @ W1 + b1, 0, dtype=np.float32)
        logits = hidden @ W2 + b2
    else:
        W, b = params['W'], params['b']
        logits = emb_sum @ W + b
    return logits


def loss_and_grad(params, X, y, d, E, H, C):
    """Returns (loss, grads_dict) for a minibatch."""
    n = X.shape[0]
    emb = params['emb']
    # Forward
    emb_sum = np.zeros((n, E), dtype=np.float32)
    for pos in range(d):
        emb_sum += emb[pos, X[:, pos]]
    if H > 0:
        W1, b1 = params['W1'], params['b1']
        W2, b2 = params['W2'], params['b2']
        pre_act = emb_sum @ W1 + b1
        hidden = np.maximum(pre_act, 0, dtype=np.float32)
        logits = hidden @ W2 + b2
    else:
        W, b = params['W'], params['b']
        logits = emb_sum @ W + b

    # Softmax + cross-entropy
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()

    # Gradient of loss w.r.t logits
    dlogits = probs
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n

    grads = {}
    if H > 0:
        # Output layer
        grads['W2'] = hidden.T @ dlogits + L2 * W2
        grads['b2'] = dlogits.sum(axis=0)
        # Hidden layer
        dhidden = dlogits @ W2.T
        dhidden[pre_act <= 0] = 0.0
        grads['W1'] = emb_sum.T @ dhidden + L2 * W1
        grads['b1'] = dhidden.sum(axis=0)
        # Embeddings
        demb_sum = dhidden @ W1.T
    else:
        grads['W'] = emb_sum.T @ dlogits + L2 * W
        grads['b'] = dlogits.sum(axis=0)
        demb_sum = dlogits @ W.T

    # Embedding gradients: demb_sum is (n, E)
    # For each position, accumulate gradient for the used indices
    g_emb = np.zeros_like(emb)
    for pos in range(d):
        idx = X[:, pos]
        np.add.at(g_emb[pos], idx, demb_sum)
    grads['emb'] = g_emb + L2 * emb
    return loss, grads


def init_params(d, E, H, C, rng):
    params = {}
    # Embeddings: small uniform
    params['emb'] = rng.uniform(-0.01, 0.01, (d, 256, E)).astype(np.float32)
    if H > 0:
        params['W1'] = rng.uniform(-1, 1, (E, H)).astype(np.float32) * math.sqrt(6.0 / E)
        params['b1'] = np.zeros(H, np.float32)
        params['W2'] = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
        params['b2'] = np.zeros(C, np.float32)
    else:
        params['W'] = rng.uniform(-1, 1, (E, C)).astype(np.float32) * math.sqrt(6.0 / E)
        params['b'] = np.zeros(C, np.float32)
    return params


def adam_update(params, grads, state, t, lr):
    for key in params:
        p = params[key]
        g = grads[key]
        m, v = state[key]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def train_model(X_tr, y_tr, X_val, y_val, d, E, H, C, rng):
    n_tr = X_tr.shape[0]
    params = init_params(d, E, H, C, rng)
    # Adam state
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    for epoch in range(max_epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            loss, grads = loss_and_grad(params, Xb, yb, d, E, H, C)
            t += 1
            adam_update(params, grads, state, t, LR)
    # Evaluate on validation
    logits_val = forward(params, X_val, d, E, H, C)
    acc = accuracy(logits_val, y_val)
    return params, acc


def save_weights(params, d, E, H, C, path):
    magic = 0x454D4244  # 'EMBD'
    header = struct.pack("<5i", magic, d, E, H, C)
    # Embeddings: (d, 256, E) -> flatten in order pos, byte, feature
    emb_bytes = params['emb'].astype('<f4').tobytes()
    if H > 0:
        W1_bytes = params['W1'].astype('<f4').tobytes()
        b1_bytes = params['b1'].astype('<f4').tobytes()
        W2_bytes = params['W2'].astype('<f4').tobytes()
        b2_bytes = params['b2'].astype('<f4').tobytes()
        out = header + emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes
    else:
        W_bytes = params['W'].astype('<f4').tobytes()
        b_bytes = params['b'].astype('<f4').tobytes()
        out = header + emb_bytes + W_bytes + b_bytes
    open(path, "wb").write(out)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Split: last 20% for tuning
    n_tune = n // 5
    X_tr, y_tr = X[:-n_tune], y[:-n_tune]
    X_val, y_val = X[-n_tune:], y[-n_tune:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_E = best_H = None

    for E in E_VALUES:
        for H in H_VALUES:
            params, acc = train_model(X_tr, y_tr, X_val, y_val, d, E, H, C, rng)
            print(f"E={E}, H={H}, val_acc={acc:.4f}")
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_E, best_H = E, H

    print(f"Best: E={best_E}, H={best_H}, val_acc={best_acc:.4f}")
    # Retrain on all data with best hyperparameters
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    final_params, _ = train_model(X, y, X, y, d, best_E, best_H, C, rng)
    save_weights(final_params, d, best_E, best_H, C, sys.argv[4])


if __name__ == "__main__":
    main()
```

```c
/* Position-aware embedding model inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: one byte class index (0..C-1).
 * Weights format: magic 0x454D4244, int32 d, E, H, C; float32 embeddings[d][256][E];
 * if H>0: W1[E][H], b1[H], W2[H][C], b2[C] else: W[E][C], b[C]. */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H < 0 || C <= 0) { fprintf(stderr, "bad header values\n"); return 3; }

    // Expected weight size
    long expected = 20L + 4L * ((long)d * 256 * E);
    if (H > 0) {
        expected += 4L * ((long)E * H + H + (long)H * C + C);
    } else {
        expected += 4L * ((long)E * C + C);
    }
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = NULL, *b1 = NULL, *W2 = NULL, *b2 = NULL, *W = NULL, *b = NULL;
    if (H > 0) {
        W1 = emb + (long)d * 256 * E;
        b1 = W1 + (long)E * H;
        W2 = b1 + H;
        b2 = W2 + (long)H * C;
    } else {
        W = emb + (long)d * 256 * E;
        b = W + (long)E * C;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * E);
    float *hidden = H > 0 ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Zero emb_sum
        for (int e = 0; e < E; e++) emb_sum[e] = 0.0f;
        // Accumulate embeddings
        for (int p = 0; p < d; p++) {
            const float *eptr = emb + ((long)p * 256 + xi[p]) * E;
            for (int e = 0; e < E; e++) emb_sum[e] += eptr[e];
        }

        if (H > 0) {
            // Hidden layer: ReLU(emb_sum * W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int e = 0; e < E; e++) sum += emb_sum[e] * W1[(long)e * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // Output layer
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            // Linear on embeddings
            for (int c = 0; c < C; c++) {
                float sum = b[c];
                for (int e = 0; e < E; e++) sum += emb_sum[e] * W[(long)e * C + c];
                logits[c] = sum;
            }
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_sum); free(hidden); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```