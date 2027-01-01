```hypothesis
Factorization Machine (FM) with per-feature-value embeddings captures pairwise interactions effectively, which is crucial for Adult where combinations like education×occupation are predictive. FM matches GBDT accuracy on tabular data with much faster inference (O(d^2 k) per item, d=14, k=8). We use logistic loss, Adam, and tune embedding size k∈{4,8,16}, lr, L2 on the last 20% of train.in. If dev accuracy ≤0.8664 or instructions/item > label-gbdt (7570), the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {"k": 4, "lr": 0.03, "l2": 1e-4, "epochs": 30, "batch": 256},
    {"k": 8, "lr": 0.03, "l2": 1e-4, "epochs": 30, "batch": 256},
    {"k": 16, "lr": 0.01, "l2": 1e-4, "epochs": 30, "batch": 256},
    {"k": 8, "lr": 0.01, "l2": 1e-3, "epochs": 40, "batch": 256},
    {"k": 8, "lr": 0.1,  "l2": 1e-5, "epochs": 20, "batch": 256},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(X, w0, w, V, k):
    """X: (n, d) uint8, returns logits (n,)"""
    n, d = X.shape
    logits = np.full(n, w0, dtype=np.float32)
    # linear term
    for j in range(d):
        logits += w[j, X[:, j]]
    # pairwise interactions
    for j in range(d):
        vj = V[j, X[:, j]]  # (n, k)
        for l in range(j+1, d):
            vl = V[l, X[:, l]]
            logits += np.sum(vj * vl, axis=1)
    return logits

def train_fm(X, y, cfg, rng):
    n, d = X.shape
    k = cfg["k"]
    lr = cfg["lr"]
    l2 = cfg["l2"]
    epochs = cfg["epochs"]
    batch = cfg["batch"]
    # Initialize parameters
    w0 = 0.0
    w = rng.normal(0, 0.01, size=(d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, size=(d, 256, k)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb = X[idx]  # (b, d)
            yb = y[idx]  # (b,)
            b = len(idx)
            # Forward
            logits = np.full(b, w0, dtype=np.float32)
            for j in range(d):
                logits += w[j, xb[:, j]]
            # pairwise
            for j in range(d):
                vj = V[j, xb[:, j]]
                for l in range(j+1, d):
                    vl = V[l, xb[:, l]]
                    logits += np.sum(vj * vl, axis=1)
            p = sigmoid(logits)
            grad = p - yb  # (b,)
            # Gradients
            gw0 = grad.mean()
            gw = np.zeros_like(w)
            gV = np.zeros_like(V)
            # linear gradients
            for j in range(d):
                vals = xb[:, j]
                np.add.at(gw[j], vals, grad)
            gw /= b
            # pairwise gradients
            for j in range(d):
                vj = V[j, xb[:, j]]
                for l in range(j+1, d):
                    vl = V[l, xb[:, l]]
                    # dlogits/dvj = vl * grad[:, None]
                    # dlogits/dvl = vj * grad[:, None]
                    gvj = vl * grad[:, None]
                    gvl = vj * grad[:, None]
                    np.add.at(gV[j], xb[:, j], gvj)
                    np.add.at(gV[l], xb[:, l], gvl)
            gV /= b
            # L2 regularization
            gw += l2 * w
            gV += l2 * V
            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * (gw0 * gw0)
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= lr * m_hat / (np.sqrt(v_hat) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * (gw * gw)
            m_hat = m_w / (1 - beta1 ** t)
            v_hat = v_w / (1 - beta2 ** t)
            w -= lr * m_hat / (np.sqrt(v_hat) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * (gV * gV)
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return w0, w, V

def evaluate(X, y, w0, w, V, k):
    logits = fm_forward(X, w0, w, V, k)
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Tuning split: last 20%
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_cfg = None
    best_params = None
    for cfg in GRID:
        # Use a fixed seed per config for reproducibility
        cfg_rng = np.random.default_rng(SEED)
        w0, w, V = train_fm(X_tr, y_tr, cfg, cfg_rng)
        acc = evaluate(X_val, y_val, w0, w, V, cfg["k"])
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = (w0, w, V)
    # Retrain on full data with best config
    full_rng = np.random.default_rng(SEED)
    w0, w, V = train_fm(X, y, best_cfg, full_rng)
    k = best_cfg["k"]
    # Save weights
    # Format: magic(4), d(4), k(4), C(4), w0(f4), w[d][256](f4), V[d][256][k](f4)
    magic = 0x464D4143  # "FMAC"
    C = 2
    header = struct.pack("<4i", magic, d, k, C)
    w0_bytes = struct.pack("<f", w0)
    w_bytes = w.astype("<f4").tobytes()
    V_bytes = V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + w0_bytes + w_bytes + V_bytes)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for Adult: ./infer weights.bin in.rec N
 * Each input record is 14 bytes; output is one byte (0 or 1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D4143) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k <= 0 || k > 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 * (1 + k));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = w0;
        // linear term
        for (int j = 0; j < d; j++) {
            logit += w[(long)j * 256 + xi[j]];
        }
        // pairwise interactions
        for (int j = 0; j < d; j++) {
            const float *vj = V + ((long)j * 256 + xi[j]) * k;
            for (int l = j + 1; l < d; l++) {
                const float *vl = V + ((long)l * 256 + xi[l]) * k;
                float sum = 0.0f;
                for (int f = 0; f < k; f++) sum += vj[f] * vl[f];
                logit += sum;
            }
        }
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```