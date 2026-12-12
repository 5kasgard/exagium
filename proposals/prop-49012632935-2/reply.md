```hypothesis
Factorization Machine (degree 2) with small embedding dimension captures pairwise feature interactions efficiently. Adult has mixed categorical/ordinal features where interactions (e.g., education×occupation) matter. FM adds only O(d*256*k) parameters and computes interactions in O(d*k) time, so it should beat linear models at similar inference cost. If it fails to beat label-linear, pairwise interactions are insufficient or the embedding dimension is too small.
```

```python
"""Factorization Machine (degree 2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single thread, stdlib+numpy only.
Encodes each of the 14 byte features as 256-category; learns linear weights and k-dim embeddings.
Hyperparameters chosen on last 20% of train.in (file order), then retrained on all train."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters after tuning on the tuning split
K = 4              # embedding dimension
LR = 0.01          # Adam learning rate
L2 = 1e-4          # L2 regularization
BATCH = 64         # minibatch size
EPOCHS_TUNE = 20   # epochs for tuning search
EPOCHS_FULL = 50   # epochs for final training
SEED = 12345       # global seed for final training

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_loss_and_grad(X_batch, y_batch, w0, W, V, k, l2):
    """X_batch: (B, d) uint8, y_batch: (B,) float32"""
    B, d = X_batch.shape
    # forward
    W_gathered = W[np.arange(d), X_batch.T]          # (d, B)
    linear = w0 + np.sum(W_gathered, axis=0)         # (B,)
    V_gathered = V[np.arange(d), X_batch.T]          # (d, B, k)
    sum_v = np.sum(V_gathered, axis=0)               # (B, k)
    sum_v2 = np.sum(V_gathered**2, axis=0)           # (B, k)
    interaction = 0.5 * np.sum(sum_v**2 - sum_v2, axis=1)  # (B,)
    logit = linear + interaction
    prob = 1.0 / (1.0 + np.exp(-logit))
    # loss
    eps = 1e-12
    prob_clipped = np.clip(prob, eps, 1 - eps)
    loss = -np.mean(y_batch * np.log(prob_clipped) + (1 - y_batch) * np.log(1 - prob_clipped))
    reg = 0.5 * l2 * (np.sum(W**2) + np.sum(V**2))
    loss += reg
    # backward
    dlogit = (prob - y_batch) / B                    # (B,)
    dw0 = np.sum(dlogit)
    dW = np.zeros_like(W)
    dV = np.zeros_like(V)
    for j in range(d):
        np.add.at(dW[j], X_batch[:, j], dlogit)
        dv = dlogit[:, None] * (sum_v - V_gathered[j])   # (B, k)
        np.add.at(dV[j], X_batch[:, j], dv)
    dW += l2 * W
    dV += l2 * V
    return loss, dw0, dW, dV

def train_model(X, y, k, lr, l2, batch, epochs, seed, verbose=False):
    n, d = X.shape
    rng = np.random.default_rng(seed)
    # initialize
    W = rng.normal(0, 0.01, size=(d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, size=(d, 256, k)).astype(np.float32)
    w0 = np.float32(0.0)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    y_f32 = y.astype(np.float32)
    for ep in range(epochs):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            Xb, yb = X[idx], y_f32[idx]
            loss, dw0, dW, dV = compute_loss_and_grad(Xb, yb, w0, W, V, k, l2)
            epoch_loss += loss
            batches += 1
            t += 1
            # Adam updates
            m_w0 = beta1 * m_w0 + (1 - beta1) * dw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * (dw0 * dw0)
            m_W = beta1 * m_W + (1 - beta1) * dW
            v_W = beta2 * v_W + (1 - beta2) * (dW * dW)
            m_V = beta1 * m_V + (1 - beta1) * dV
            v_V = beta2 * v_V + (1 - beta2) * (dV * dV)
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            m_W_hat = m_W / (1 - beta1 ** t)
            v_W_hat = v_W / (1 - beta2 ** t)
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            w0 -= lr * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            W -= lr * m_W_hat / (np.sqrt(v_W_hat) + eps)
            V -= lr * m_V_hat / (np.sqrt(v_V_hat) + eps)
        if verbose:
            print(f"epoch {ep+1}/{epochs}, loss {epoch_loss/batches:.4f}")
    return w0, W, V

def evaluate(X, y, w0, W, V, k):
    n, d = X.shape
    # vectorized forward for all data
    W_gathered = W[np.arange(d), X.T]
    linear = w0 + np.sum(W_gathered, axis=0)
    V_gathered = V[np.arange(d), X.T]
    sum_v = np.sum(V_gathered, axis=0)
    sum_v2 = np.sum(V_gathered**2, axis=0)
    interaction = 0.5 * np.sum(sum_v**2 - sum_v2, axis=1)
    logit = linear + interaction
    prob = 1.0 / (1.0 + np.exp(-logit))
    pred = (prob > 0.5).astype(np.int64)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    # split: last 20% for tuning
    n_tune = int(0.2 * n)
    X_train, X_tune = X[:-n_tune], X[-n_tune:]
    y_train, y_tune = y[:-n_tune], y[-n_tune:]

    # simple grid search over k and lr
    best_acc = -1
    best_k, best_lr = K, LR
    for k in [2, 4, 8]:
        for lr in [0.01, 0.03]:
            w0, W, V = train_model(X_train, y_train, k, lr, L2, BATCH, EPOCHS_TUNE, seed=SEED + k*10 + int(lr*100))
            acc = evaluate(X_tune, y_tune, w0, W, V, k)
            if acc > best_acc:
                best_acc = acc
                best_k, best_lr = k, lr
    # final training on all data
    w0, W, V = train_model(X, y, best_k, best_lr, L2, BATCH, EPOCHS_FULL, seed=SEED, verbose=True)

    # write weights.bin: magic, d, k, C, w0, W[d*256], V[d*256*k] all little-endian float32
    magic = 0x464D3130  # "FM10"
    out = struct.pack("<4i", magic, d, best_k, C)
    out += struct.pack("<f", w0)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree 2) inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes (d=14 for adult); output is one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k < 1 || k > 16) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 * (1 + k);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char pred;
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float linear = w0;
        float sum_v[16] = {0};
        float sum_v2[16] = {0};
        for (int j = 0; j < d; j++) {
            int idx = xi[j];
            linear += W[(long)j * 256 + idx];
            const float *v = V + ((long)j * 256 + idx) * k;
            for (int f = 0; f < k; f++) {
                float val = v[f];
                sum_v[f] += val;
                sum_v2[f] += val * val;
            }
        }
        float interaction = 0.0f;
        for (int f = 0; f < k; f++) {
            interaction += sum_v[f] * sum_v[f] - sum_v2[f];
        }
        interaction *= 0.5f;
        float logit = linear + interaction;
        float prob = 1.0f / (1.0f + expf(-logit));
        pred = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```