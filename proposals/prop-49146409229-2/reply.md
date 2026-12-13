```hypothesis
Factorization Machines (FM) model pairwise feature interactions via low-rank factorized vectors, which is highly effective for tabular data with categorical features like Adult. The FM captures interactions that linear models miss, while remaining much faster and smaller than GBDT or MLP. Hyperparameters (latent dimension k, learning rate, regularization) are chosen on the last 20% of train.in. If dev accuracy does not exceed label-linear (0.8524), the approach fails.
```

```python
import json, math, struct, sys, os

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.005, 0.001]
L2_CHOICES = [0.001, 0.0001]
MAX_EPOCHS = 50
BATCH = 256
VAL_FRACTION = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_predict(indices, w0, w, V, k):
    """indices: array of feature indices for one example (length d=14)"""
    linear = w0 + w[indices].sum()
    inter = 0.0
    for f in range(k):
        v = V[indices, f]
        sum_v = v.sum()
        sum_v2 = (v * v).sum()
        inter += 0.5 * (sum_v * sum_v - sum_v2)
    return linear + inter


def fm_grad(indices, target, w0, w, V, k):
    """Compute gradients for one example. target in {0,1}."""
    # sigmoid
    p = fm_predict(indices, w0, w, V, k)
    sig = 1.0 / (1.0 + math.exp(-p))
    err = sig - target  # derivative of BCE loss
    # gradients
    gw0 = err
    gw = np.zeros_like(w)
    gV = np.zeros_like(V)
    for f in range(k):
        v = V[indices, f]
        sum_v = v.sum()
        for idx in indices:
            gw[idx] += err
            gV[idx, f] += err * (sum_v - v[np.where(indices == idx)[0][0]])
    return gw0, gw, gV


def train_fm(X_idx, y, k, lr, l2, epochs, batch_size, rng, verbose=False):
    n, d = X_idx.shape
    num_feat = d * 256
    w0 = 0.0
    w = np.zeros(num_feat, dtype=np.float32)
    V = rng.normal(0, 0.01, size=(num_feat, k)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            # accumulate gradients over batch
            bw0 = 0.0
            bw = np.zeros_like(w)
            bV = np.zeros_like(V)
            for i in idx:
                indices = X_idx[i]
                target = y[i]
                gw0, gw, gV = fm_grad(indices, target, w0, w, V, k)
                bw0 += gw0
                bw += gw
                bV += gV
            bw0 /= len(idx)
            bw /= len(idx)
            bV /= len(idx)
            # L2 regularization
            bw += l2 * w
            bV += l2 * V
            t += 1
            # Adam update
            m_w0 = beta1 * m_w0 + (1 - beta1) * bw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * bw0 * bw0
            m_w = beta1 * m_w + (1 - beta1) * bw
            v_w = beta2 * v_w + (1 - beta2) * bw * bw
            m_V = beta1 * m_V + (1 - beta1) * bV
            v_V = beta2 * v_V + (1 - beta2) * bV * bV
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            w0 -= lr * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            w -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
            V -= lr * m_V_hat / (np.sqrt(v_V_hat) + eps)
    return w0, w, V


def eval_fm(X_idx, y, w0, w, V, k):
    correct = 0
    for i in range(len(y)):
        p = fm_predict(X_idx[i], w0, w, V, k)
        pred = 1 if p > 0 else 0
        if pred == y[i]:
            correct += 1
    return correct / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    n = X.shape[0]
    # Convert to feature indices: each column j, value v -> index = j*256 + v
    X_idx = np.empty_like(X, dtype=np.int32)
    for j in range(d):
        X_idx[:, j] = j * 256 + X[:, j]
    # Split for tuning: last 20% in file order
    split = int(n * (1 - VAL_FRACTION))
    X_train, X_val = X_idx[:split], X_idx[split:]
    y_train, y_val = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_model = None
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                w0, w, V = train_fm(X_train, y_train, k, lr, l2, MAX_EPOCHS, BATCH, rng)
                acc = eval_fm(X_val, y_val, w0, w, V, k)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_model = (w0, w, V)
    print(f"Best params: k={best_params[0]}, lr={best_params[1]}, l2={best_params[2]}, val_acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on full data
    k, lr, l2 = best_params
    w0, w, V = train_fm(X_idx, y, k, lr, l2, MAX_EPOCHS, BATCH, rng)
    # Save weights
    num_feat = d * 256
    magic = 0x464D3101  # 'FM1' with version
    out = struct.pack("<4i", magic, d, k, num_feat)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3101) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], num_feat = hd[3];
    if (d != 14 || num_feat != d * 256 || k <= 0 || k > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * num_feat * (1 + k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + num_feat;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float linear = w0;
        float sum_v[64] = {0};
        float sum_v2[64] = {0};
        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            linear += w[idx];
            for (int f = 0; f < k; f++) {
                float v = V[(long)idx * k + f];
                sum_v[f] += v;
                sum_v2[f] += v * v;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) {
            inter += 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);
        }
        float score = linear + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```