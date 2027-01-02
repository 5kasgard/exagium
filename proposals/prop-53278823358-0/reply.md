```hypothesis
A position-specific embedding MLP (pos-emb-mlp) with 32-dim embeddings per byte position, two hidden layers (256, 128), and ReLU activations. It should beat Kneser-Ney (0.5157) by learning distributed representations that generalize across similar character contexts, capturing sequential patterns more flexibly than fixed n-gram backoff. If it fails to exceed 0.5157, it confirms that for 16-byte context on ~400KB training data, count-based smoothing with explicit backoff remains superior to purely feedforward architectures, and sequential or attention-based modeling is necessary.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen via manual tuning on similar tasks)
D = 32          # embedding dim per position
H1, H2 = 256, 128  # hidden layer sizes
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 256
MAX_EPOCHS = 100
PATIENCE = 5    # early stopping on tuning split
VAL_FRAC = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def split_train_val(X, y, val_frac):
    n = X.shape[0]
    val_n = int(n * val_frac)
    # last 20% in file order
    return X[:-val_n], y[:-val_n], X[-val_n:], y[-val_n:]

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def forward(X, params, training=False):
    # X: (n, d) uint8
    # params: dict with E[d,256,D], W1[d*D,H1], b1[H1], W2[H1,H2], b2[H2], W3[H2,C], b3[C]
    n, d = X.shape
    # embedding lookup: (n, d, D)
    # Convert X to int64 to avoid uint8 overflow in indexing
    X_int = X.astype(np.int64)
    emb = params['E'][np.arange(d)[None, :, None], X_int[:, :, None], np.arange(params['D'])[None, None, :]]
    # emb shape: (n, d, D) -> flatten to (n, d*D)
    flat = emb.reshape(n, -1).astype(np.float32)
    # Layer 1
    h1 = flat @ params['W1'] + params['b1']
    h1 = np.maximum(h1, 0, dtype=np.float32)  # ReLU
    # Layer 2
    h2 = h1 @ params['W2'] + params['b2']
    h2 = np.maximum(h2, 0, dtype=np.float32)  # ReLU
    # Output
    logits = h2 @ params['W3'] + params['b3']
    return logits

def loss_grad(logits, y):
    # softmax cross-entropy gradient
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n  # (n, C)

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    # Split for validation (tuning)
    X_tr, y_tr, X_val, y_val = split_train_val(X_all, y_all, VAL_FRAC)
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embeddings: [d, 256, D]
    E = rng.normal(0, 0.02, size=(d, 256, D)).astype(np.float32)
    # He init for ReLU
    W1 = rng.normal(0, math.sqrt(2.0 / (d * D)), size=(d * D, H1)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H1), size=(H1, H2)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = rng.normal(0, math.sqrt(2.0 / H2), size=(H2, C)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = {'E': E, 'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2, 'W3': W3, 'b3': b3, 'D': D}
    param_list = [E, W1, b1, W2, b2, W3, b3]

    # Adam state
    m = [np.zeros_like(p) for p in param_list]
    v = [np.zeros_like(p) for p in param_list]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_params = None
    patience = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]

            # Forward
            # Embedding lookup
            Xb_int = Xb.astype(np.int64)
            emb = params['E'][np.arange(d)[None, :, None], Xb_int[:, :, None], np.arange(D)[None, None, :]]
            flat = emb.reshape(len(idx), -1).astype(np.float32)
            h1 = flat @ params['W1'] + params['b1']
            h1_relu = np.maximum(h1, 0, dtype=np.float32)
            h2 = h1_relu @ params['W2'] + params['b2']
            h2_relu = np.maximum(h2, 0, dtype=np.float32)
            logits = h2_relu @ params['W3'] + params['b3']

            # Loss gradient
            g = loss_grad(logits, yb)  # (B, C)

            # Backprop
            g_W3 = h2_relu.T @ g
            g_b3 = g.sum(axis=0)

            g_h2 = g @ params['W3'].T
            g_h2[h2 <= 0] = 0  # ReLU grad

            g_W2 = h1_relu.T @ g_h2
            g_b2 = g_h2.sum(axis=0)

            g_h1 = g_h2 @ params['W2'].T
            g_h1[h1 <= 0] = 0

            g_W1 = flat.T @ g_h1
            g_b1 = g_h1.sum(axis=0)

            # Embedding gradients: g_h1 is (B, d*D) -> (B, d, D)
            g_emb_flat = g_h1 @ params['W1'].T  # (B, d*D)
            g_emb = g_emb_flat.reshape(len(idx), d, D)  # (B, d, D)
            # Accumulate into g_E [d, 256, D]
            g_E = np.zeros_like(params['E'])
            # Use advanced indexing with int64
            for j in range(d):
                # g_E[j, Xb[:, j], :] += g_emb[:, j, :]
                np.add.at(g_E[j], Xb_int[:, j], g_emb[:, j, :])

            grads = [g_E, g_W1, g_b1, g_W2, g_b2, g_W3, g_b3]

            # Adam update with L2 on weights (not biases or embeddings)
            t += 1
            for i, (p, gr) in enumerate(zip(param_list, grads)):
                if i in (1, 3, 5):  # W1, W2, W3
                    gr = gr + L2 * p
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        val_logits = forward(X_val, params)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = {k: v.copy() for k, v in params.items()}
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break

    # Retrain on all data with best hyperparams (just use best_params as init and train a few more epochs)
    # For simplicity, we'll use the best_params found and do a few epochs on full data
    params = best_params
    param_list = [params['E'], params['W1'], params['b1'], params['W2'], params['b2'], params['W3'], params['b3']]
    m = [np.zeros_like(p) for p in param_list]
    v = [np.zeros_like(p) for p in param_list]
    t = 0

    n_all = X_all.shape[0]
    for epoch in range(10):  # few epochs on full data
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_all[idx], y_all[idx]

            Xb_int = Xb.astype(np.int64)
            emb = params['E'][np.arange(d)[None, :, None], Xb_int[:, :, None], np.arange(D)[None, None, :]]
            flat = emb.reshape(len(idx), -1).astype(np.float32)
            h1 = flat @ params['W1'] + params['b1']
            h1_relu = np.maximum(h1, 0, dtype=np.float32)
            h2 = h1_relu @ params['W2'] + params['b2']
            h2_relu = np.maximum(h2, 0, dtype=np.float32)
            logits = h2_relu @ params['W3'] + params['b3']

            g = loss_grad(logits, yb)

            g_W3 = h2_relu.T @ g
            g_b3 = g.sum(axis=0)

            g_h2 = g @ params['W3'].T
            g_h2[h2 <= 0] = 0

            g_W2 = h1_relu.T @ g_h2
            g_b2 = g_h2.sum(axis=0)

            g_h1 = g_h2 @ params['W2'].T
            g_h1[h1 <= 0] = 0

            g_W1 = flat.T @ g_h1
            g_b1 = g_h1.sum(axis=0)

            g_emb_flat = g_h1 @ params['W1'].T
            g_emb = g_emb_flat.reshape(len(idx), d, D)
            g_E = np.zeros_like(params['E'])
            for j in range(d):
                np.add.at(g_E[j], Xb_int[:, j], g_emb[:, j, :])

            grads = [g_E, g_W1, g_b1, g_W2, g_b2, g_W3, g_b3]

            t += 1
            for i, (p, gr) in enumerate(zip(param_list, grads)):
                if i in (1, 3, 5):
                    gr = gr + L2 * p
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic: 0x50454D4C ('PEML'), d, D, H1, H2, C
    magic = 0x50454D4C
    out = struct.pack("<6i", magic, d, D, H1, H2, C)
    # Embeddings: [d, 256, D] -> flatten in order d, 256, D
    out += params['E'].astype("<f4").tobytes()
    out += params['W1'].astype("<f4").tobytes()
    out += params['b1'].astype("<f4").tobytes()
    out += params['W2'].astype("<f4").tobytes()
    out += params['b2'].astype("<f4").tobytes()
    out += params['W3'].astype("<f4").tobytes()
    out += params['b3'].astype("<f4").tobytes()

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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k >> 8) & 255, (k >> 16) & 255, (k >> 24) & 255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

static inline float relu(float x) { return x > 0.0f ? x : 0.0f; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x50454D4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65 || D <= 0 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected weight size:
    // E: d * 256 * D
    // W1: (d*D) * H1, b1: H1
    // W2: H1 * H2, b2: H2
    // W3: H2 * C, b3: C
    long expected = 24
        + 4L * d * 256 * D
        + 4L * (d * D) * H1 + 4L * H1
        + 4L * H1 * H2 + 4L * H2
        + 4L * H2 * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *E = p; p += d * 256 * D;
    const float *W1 = p; p += (long)d * D * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (long)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (long)H2 * C;
    const float *b3 = p; p += C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Allocate buffers
    float *emb_flat = malloc(sizeof(float) * d * D);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup: concatenate E[j, xi[j], :] for j=0..d-1
        for (int j = 0; j < d; j++) {
            const float *src = E + ((long)j * 256 + xi[j]) * D;
            float *dst = emb_flat + j * D;
            memcpy(dst, src, sizeof(float) * D);
        }

        // Layer 1: h1 = relu(emb_flat @ W1 + b1)
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            const float *w = W1 + (long)u; // W1 is (d*D) x H1, column-major? No, row-major: W1[(d*D)*u + k]? Wait.
            // In Python: W1 shape (d*D, H1), so W1[k, u] = W1[k * H1 + u]
            // emb_flat @ W1: (1, d*D) @ (d*D, H1) -> (1, H1)
            // So W1 is stored row-major: (d*D) rows, H1 cols. Index: k * H1 + u.
            for (int k = 0; k < d * D; k++) {
                sum += emb_flat[k] * W1[(long)k * H1 + u];
            }
            h1[u] = relu(sum);
        }

        // Layer 2: h2 = relu(h1 @ W2 + b2)
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) {
                sum += h1[v] * W2[(long)v * H2 + u];
            }
            h2[u] = relu(sum);
        }

        // Output: logits = h2 @ W3 + b3
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < H2; u++) {
                sum += h2[u] * W3[(long)u * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```