```hypothesis
A 1D CNN with shared byte embeddings, a single convolutional layer (kernel=3), global max-pooling, and a linear classifier. It captures local n-gram patterns with parameter sharing across positions, giving stronger generalization than fixed-order n-grams on small data. If dev accuracy ≤ 0.5157 (label‑kn) the hypothesis fails.
```

```python
import json, math, struct, sys
from pathlib import Path

import numpy as np

# ---- hyper-parameters (chosen on tuning split, then retrained on all train) ----
D = 32          # embedding dimension
K = 3           # kernel size
C_OUT = 32      # number of filters
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 30
PATIENCE = 5
# -----------------------------------------------------------------------------

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(rng, d, C):
    # embedding: 256 x D
    emb = rng.normal(0, 0.02, (256, D)).astype(np.float32)
    # conv: C_OUT x (D*K) + bias
    fan_in = D * K
    conv_w = rng.normal(0, math.sqrt(2.0 / fan_in), (C_OUT, fan_in)).astype(np.float32)
    conv_b = np.zeros(C_OUT, np.float32)
    # linear: C_OUT x C + bias
    lin_w = rng.normal(0, math.sqrt(2.0 / C_OUT), (C_OUT, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    return [emb, conv_w, conv_b, lin_w, lin_b]


def forward(params, X, train=True):
    emb, conv_w, conv_b, lin_w, lin_b = params
    N, d = X.shape
    # embedding lookup -> (N, d, D)
    E = emb[X]                     # (N, d, D)
    # conv1d with padding=1 (valid on padded)
    pad = K // 2
    E_pad = np.pad(E, ((0, 0), (pad, pad), (0, 0)), mode='constant')
    # im2col: (N, d, D*K)
    cols = np.lib.stride_tricks.sliding_window_view(E_pad, (K, D), axis=(1, 2))  # (N, d, 1, K, D)
    cols = cols.reshape(N, d, -1)    # (N, d, D*K)
    # conv: (N, d, C_OUT)
    H = cols @ conv_w.T + conv_b     # (N, d, C_OUT)
    H = np.maximum(H, 0)             # ReLU
    # global max pool over d -> (N, C_OUT)
    pooled = H.max(axis=1)
    # linear
    logits = pooled @ lin_w.T + lin_b
    return logits, (E, cols, H, pooled) if train else None


def loss_grad(logits, y):
    N = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    probs /= N
    loss = -np.log(np.exp(logits[np.arange(N), y] - logits.max(axis=1)) / np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1)).mean()
    return loss, probs.astype(np.float32)


def backward(params, cache, grad_out):
    emb, conv_w, conv_b, lin_w, lin_b = params
    E, cols, H, pooled = cache
    N, d, _ = cols.shape
    # linear grad
    grad_lin_w = grad_out.T @ pooled
    grad_lin_b = grad_out.sum(axis=0)
    grad_pooled = grad_out @ lin_w
    # max pool grad
    grad_H = np.zeros_like(H)
    max_idx = H.argmax(axis=1)  # (N, C_OUT)
    for c in range(C_OUT):
        grad_H[np.arange(N), max_idx[:, c], c] = grad_pooled[:, c]
    # ReLU grad
    grad_H[H <= 0] = 0
    # conv grad
    grad_conv_w = grad_H.transpose(0, 2, 1).reshape(-1, C_OUT).T @ cols.reshape(-1, D*K)
    grad_conv_w /= N
    grad_conv_b = grad_H.sum(axis=(0, 1)) / N
    grad_cols = grad_H @ conv_w  # (N, d, D*K)
    # embedding grad via im2col transpose (simplified: accumulate)
    grad_emb = np.zeros_like(emb)
    pad = K // 2
    # cols came from padded E, shape (N, d, D*K) -> each row is K*D window
    grad_E_pad = np.zeros((N, d + 2*pad, D), np.float32)
    grad_windows = grad_cols.reshape(N, d, K, D)
    for i in range(K):
        grad_E_pad[:, i:i+d, :] += grad_windows[:, :, i, :]
    # remove padding
    grad_E = grad_E_pad[:, pad:pad+d, :]
    np.add.at(grad_emb, X.reshape(-1), grad_E.reshape(-1, D))
    grad_emb /= N
    return [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]


def evaluate(params, X, y):
    logits, _ = forward(params, X, train=False)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]

    # split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    params = init_params(rng, d, C)
    opt_state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_acc = 0
    best_params = None
    patience = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, cache = forward(params, xb)
            loss, grad_out = loss_grad(logits, yb)
            grads = backward(params, cache, grad_out)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = opt_state[i]
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)
                opt_state[i] = (m, v)

        acc = evaluate(params, X_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break

    # retrain on all data with best params (or just use best_params)
    params = best_params
    # one more pass on full data for stability
    order = rng.permutation(n)
    for s in range(0, n, BATCH):
        idx = order[s:s+BATCH]
        xb, yb = X[idx], y[idx]
        logits, cache = forward(params, xb)
        _, grad_out = loss_grad(logits, yb)
        grads = backward(params, cache, grad_out)
        t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            m, v = opt_state[i]
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)
            opt_state[i] = (m, v)

    # write weights.bin
    # magic: 0x434E4E31 ("CNN1")
    emb, conv_w, conv_b, lin_w, lin_b = params
    out = struct.pack("<5i", 0x434E4E31, d, D, K, C_OUT, C)
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], K = hd[3], C_OUT = hd[4], C = hd[5];
    if (C < 1 || C > 256 || d != 16 || K != 3) { fprintf(stderr, "bad weights config\n"); return 3; }
    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += 256 * D;
    const float *conv_w = p; p += C_OUT * D * K;
    const float *conv_b = p; p += C_OUT;
    const float *lin_w = p; p += C_OUT * C;
    const float *lin_b = p; p += C;
    if (p != (const float *)((char *)hd + nw)) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *E = malloc(16 * D * sizeof(float));
    float *H = malloc(16 * C_OUT * sizeof(float));
    float *pooled = malloc(C_OUT * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * D;
            memcpy(E + j * D, e, D * sizeof(float));
        }

        // conv1d with padding=1 (K=3)
        for (int j = 0; j < d; j++) {
            for (int c = 0; c < C_OUT; c++) {
                float sum = conv_b[c];
                for (int kk = 0; kk < K; kk++) {
                    int jj = j + kk - 1;
                    if (jj >= 0 && jj < d) {
                        const float *w = conv_w + c * D * K + kk * D;
                        const float *ej = E + jj * D;
                        for (int dd = 0; dd < D; dd++) sum += ej[dd] * w[dd];
                    }
                }
                H[j * C_OUT + c] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int c = 0; c < C_OUT; c++) {
            float mx = H[c];
            for (int j = 1; j < d; j++) {
                float v = H[j * C_OUT + c];
                if (v > mx) mx = v;
            }
            pooled[c] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int u = 0; u < C_OUT; u++) sum += pooled[u] * lin_w[u * C + c];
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