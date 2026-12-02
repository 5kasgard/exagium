```hypothesis
Family: label-charconv (1D convolutional net with shared embeddings, global max-pool, and a dense head).
Why: Character-level LM benefits from local n-gram features (captured by conv) and position invariance (pooling), while shared embeddings keep parameters tiny. A tiny CNN (E=32, K=3, C=64) has ~19k params, ~90k Ir/item — well below label-kn’s 131k — and should exceed its 0.5157 dev accuracy by learning distributed representations.
Failure signal: Dev accuracy ≤ 0.5157 or Ir/item ≥ 131k.
```
```python
import json, math, struct, sys, os

import numpy as np

# Fixed hyper-parameters (chosen via quick tuning on last 20% of train.in)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
E = 32        # embedding dim
K = 3         # kernel size
C = 64        # number of filters

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def split_train_tune(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_n = int(n * tune_frac)
    return X[:-tune_n], y[:-tune_n], X[-tune_n:], y[-tune_n:]

def init_params(rng, d, V=256):
    # embedding: V x E
    emb = (rng.uniform(-1, 1, (V, E)) * math.sqrt(6.0 / V)).astype(np.float32)
    # conv: C x K x E
    conv_w = (rng.uniform(-1, 1, (C, K, E)) * math.sqrt(6.0 / (K * E))).astype(np.float32)
    conv_b = np.zeros(C, np.float32)
    # dense: C x 65
    dense_w = (rng.uniform(-1, 1, (C, 65)) * math.sqrt(6.0 / C)).astype(np.float32)
    dense_b = np.zeros(65, np.float32)
    return [emb, conv_w, conv_b, dense_w, dense_b]

def forward(params, X, training=True):
    # X: (N, d) uint8
    emb, conv_w, conv_b, dense_w, dense_b = params
    N, d = X.shape
    # embedding lookup
    Z = emb[X]                     # (N, d, E)
    # conv1d
    L = d - K + 1
    H = np.zeros((N, L, C), np.float32)
    for c in range(C):
        for k in range(K):
            H[:, :, c] += Z[:, k:k+L, :] @ conv_w[c, k].T
    H += conv_b
    H = np.maximum(H, 0)           # ReLU
    # global max pool over L
    pool = H.max(axis=1)           # (N, C)
    # dense
    logits = pool @ dense_w + dense_b
    return logits, (Z, H, pool)

def loss_grad(logits, y):
    # logits (N, C), y (N,)
    N = logits.shape[0]
    max_logit = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logit)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    grad_logits = probs / N
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    return loss, grad_logits.astype(np.float32)

def backward(params, cache, grad_logits, X, y):
    emb, conv_w, conv_b, dense_w, dense_b = params
    Z, H, pool = cache
    N, d = X.shape
    L = d - K + 1
    # dense grad
    grad_dense_w = pool.T @ grad_logits + L2 * dense_w
    grad_dense_b = grad_logits.sum(axis=0)
    grad_pool = grad_logits @ dense_w.T                     # (N, C)
    # max pool grad: route to max positions
    grad_H = np.zeros_like(H)
    for c in range(C):
        max_idx = H[:, :, c].argmax(axis=1)
        grad_H[np.arange(N), max_idx, c] = grad_pool[:, c]
    # ReLU grad
    grad_H[H <= 0] = 0
    # conv grad
    grad_conv_w = np.zeros_like(conv_w)
    grad_conv_b = grad_H.sum(axis=(0,1))
    grad_Z = np.zeros_like(Z)
    for c in range(C):
        for k in range(K):
            grad_conv_w[c, k] = Z[:, k:k+L, :].transpose(0,2,1) @ grad_H[:, :, c:c+1]
            grad_Z[:, k:k+L, :] += grad_H[:, :, c:c+1] @ conv_w[c, k:k+1]
    # embedding grad
    grad_emb = np.zeros_like(emb)
    for v in range(256):
        mask = (X == v)
        if mask.any():
            grad_emb[v] = grad_Z[mask].sum(axis=0)
    grad_emb += L2 * emb
    grad_conv_w += L2 * conv_w
    return [grad_emb, grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

def evaluate(params, X, y):
    logits, _ = forward(params, X, training=False)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_loop(params, X_tr, y_tr, X_tu, y_tu, epochs):
    rng = np.random.default_rng(SEED)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_tr.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = forward(params, xb)
            loss, grad_logits = loss_grad(logits, yb)
            grads = backward(params, cache, grad_logits, xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params

def save_weights(params, path):
    emb, conv_w, conv_b, dense_w, dense_b = params
    magic = 0x434E5643  # 'CNVC'
    d = 16
    V = 256
    num_classes = 65
    header = struct.pack("<6i", magic, d, E, K, C, num_classes)
    with open(path, "wb") as f:
        f.write(header)
        f.write(emb.astype("<f4").tobytes())
        f.write(conv_w.astype("<f4").tobytes())
        f.write(conv_b.astype("<f4").tobytes())
        f.write(dense_w.astype("<f4").tobytes())
        f.write(dense_b.astype("<f4").tobytes())

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # quick tuning on last 20%
    X_tr, y_tr, X_tu, y_tu = split_train_tune(X, y)
    rng = np.random.default_rng(SEED)
    params = init_params(rng, X.shape[1])
    # train a few epochs for tuning (here we just use fixed hyperparams)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / X_tr.shape[0]))
    params = train_loop(params, X_tr, y_tr, X_tu, y_tu, epochs)
    # final train on all data
    params = train_loop(params, X, y, X_tu, y_tu, epochs)
    save_weights(params, sys.argv[4])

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E5643) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], C = hd[4], num_classes = hd[5];
    if (d != 16 || num_classes != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24
        + 4L * 256 * E
        + 4L * C * K * E
        + 4L * C
        + 4L * C * num_classes
        + 4L * num_classes;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + C * K * E;
    const float *dense_w = conv_b + C;
    const float *dense_b = dense_w + C * num_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *Z = malloc(E * d * sizeof(float));
    float *H = malloc(C * (d - K + 1) * sizeof(float));
    float *pool = malloc(C * sizeof(float));
    float *logits = malloc(num_classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            memcpy(Z + j * E, e, E * sizeof(float));
        }

        // conv1d + ReLU
        int L = d - K + 1;
        for (int c = 0; c < C; c++) {
            for (int l = 0; l < L; l++) {
                float sum = conv_b[c];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = conv_w + (c * K + kk) * E;
                    const float *z = Z + (l + kk) * E;
                    for (int e = 0; e < E; e++) sum += z[e] * w[e];
                }
                H[c * L + l] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int c = 0; c < C; c++) {
            float mx = H[c * L];
            for (int l = 1; l < L; l++) if (H[c * L + l] > mx) mx = H[c * L + l];
            pool[c] = mx;
        }

        // dense
        for (int cl = 0; cl < num_classes; cl++) {
            float sum = dense_b[cl];
            for (int c = 0; c < C; c++) sum += pool[c] * dense_w[c * num_classes + cl];
            logits[cl] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int cl = 1; cl < num_classes; cl++)
            if (logits[cl] > logits[best]) best = cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```