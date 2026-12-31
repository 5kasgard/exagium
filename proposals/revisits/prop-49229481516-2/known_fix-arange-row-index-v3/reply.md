```hypothesis
Family: label-fm (Factorization Machine). Adult has 14 features (6 ordinal, 8 categorical) already quantized to 256 values each. A binary FM with a small factor dimension k learns all pairwise interactions via low-rank embeddings, improving on linear models while keeping inference O(k·d). We select k on the tuning split (last 20% of train.in) and train on all data. Failure: dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 2325 (label-mlp16).
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameters
SEED = 1
LR = 0.01
BATCH = 256
EPOCHS = 20
K_CANDIDATES = [2, 4, 8, 16]  # chosen on tuning split
VAL_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(X, bias, W, V):
    # X: (N, d) uint8
    # W: (d, 256) float32
    # V: (d, 256, k) float32
    N, d = X.shape
    k = V.shape[2]
    # linear part
    lin = bias + np.sum(W[np.arange(d), X.T], axis=0)  # (N,)
    # interaction part
    inter = np.zeros(N, dtype=np.float32)
    for f in range(k):
        Vf = V[:, :, f]  # (d, 256)
        s = np.sum(Vf[np.arange(d), X.T], axis=0)  # (N,)
        sq = np.sum(Vf[np.arange(d), X.T] ** 2, axis=0)  # (N,)
        inter += 0.5 * (s * s - sq)
    return lin + inter

def train_fm(X, y, k, rng):
    N, d = X.shape
    # initialize parameters
    bias = 0.0
    W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]  # (B, d)
            yb = y[idx]  # (B,)
            B = len(yb)
            # forward
            scores = fm_forward(xb, bias, W, V)
            p = sigmoid(scores)
            grad = (p - yb).astype(np.float32)  # (B,)
            # gradients
            db = grad.mean()
            # linear weights gradient
            dW = np.zeros_like(W)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(dW[j], vals, grad)
            dW /= B
            # factor weights gradient
            dV = np.zeros_like(V)
            for f in range(k):
                Vf = V[:, :, f]
                s = np.sum(Vf[np.arange(d), xb.T], axis=0)  # (B,)
                for j in range(d):
                    vals = xb[:, j]
                    # derivative: grad * (s - Vf[j, vals])
                    term = grad * (s - Vf[j, vals])
                    np.add.at(dV[j, :, f], vals, term)
            dV /= B
            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * db
            v_bias = beta2 * v_bias + (1 - beta2) * db * db
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # W
            m_W = beta1 * m_W + (1 - beta1) * dW
            v_W = beta2 * v_W + (1 - beta2) * dW * dW
            m_hat = m_W / (1 - beta1 ** t)
            v_hat = v_W / (1 - beta2 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * dV
            v_V = beta2 * v_V + (1 - beta2) * dV * dV
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_hat / (np.sqrt(v_hat) + eps)
    return bias, W, V

def evaluate(X, y, bias, W, V):
    scores = fm_forward(X, bias, W, V)
    pred = (scores > 0).astype(np.int64)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]
    val_size = int(N * VAL_FRAC)
    train_idx = slice(0, N - val_size)
    val_idx = slice(N - val_size, N)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)
    best_k, best_acc = None, -1.0
    for k in K_CANDIDATES:
        # train on train_idx
        rng_k = np.random.default_rng(SEED + k)  # deterministic per k
        bias, W, V = train_fm(X_train, y_train, k, rng_k)
        acc = evaluate(X_val, y_val, bias, W, V)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # final training on all data with best_k
    rng_final = np.random.default_rng(SEED + best_k * 100)
    bias, W, V = train_fm(X, y, best_k, rng_final)

    # write weights: magic, d, k, C=2, bias, W, V
    magic = 0x464D3132  # "FM12" little-endian
    out = struct.pack("<4i", magic, d, best_k, 2)
    out += struct.pack("<f", bias)
    out += W.astype("<f4").tobytes()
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = (int)hd[1], k = (int)hd[2], C = (int)hd[3];
    if (C != 2 || d != 14 || k < 1 || k > 16) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = bias;
        // linear part
        for (int j = 0; j < d; j++) score += W[j * 256 + xi[j]];
        // interaction part
        for (int f = 0; f < k; f++) {
            const float *Vf = V + (long)f * d * 256;
            float sum = 0.0f, sq = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = Vf[j * 256 + xi[j]];
                sum += v; sq += v * v;
            }
            score += 0.5f * (sum * sum - sq);
        }
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```