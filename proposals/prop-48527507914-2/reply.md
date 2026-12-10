```hypothesis
Family: label-fm (binary factorization machine of order 2).
Why: Adult income has strong feature interactions (e.g., education–occupation, capital–hours). FM captures pairwise interactions with low-rank embeddings, improving over linear while staying fast and small.
Failure signal: If dev accuracy ≤ label-linear (0.8524), interactions don't help or rank too small.
```

```python
import os
os.environ['OMP_NUM_THREADS'] = '1'
import json, math, struct, sys
import numpy as np

H = 8  # default embedding dim, will be tuned
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_fm(X, y, k, lr, l2, epochs, batch, rng, verbose=False):
    n, d = X.shape
    # parameters
    bias = np.float32(0.0)
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    emb = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin = np.zeros_like(linear); v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(emb); v_emb = np.zeros_like(emb)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            bsize = len(idx)
            # forward
            lin_sum = np.zeros(bsize, np.float32)
            sum_v = np.zeros((bsize, k), np.float32)
            sum_sq_v = np.zeros(bsize, np.float32)
            for j in range(d):
                vals = xb[:, j]
                lin_sum += linear[j, vals]
                vj = emb[j, vals]               # (b, k)
                sum_v += vj
                sum_sq_v += np.sum(vj * vj, axis=1)
            inter = 0.5 * (np.sum(sum_v * sum_v, axis=1) - sum_sq_v)
            logits = bias + lin_sum + inter
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)   # (b,)
            # gradients
            g_bias = grad.mean()
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(emb)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_lin[j], vals, grad)
                vj = emb[j, vals]
                factor = grad[:, None] * (sum_v - vj)   # (b, k)
                np.add.at(g_emb[j], vals, factor)
            g_lin /= bsize
            g_emb /= bsize
            # L2
            g_lin += l2 * linear
            g_emb += l2 * emb
            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= lr * (m_bias / (1 - beta1**t)) / (np.sqrt(v_bias / (1 - beta2**t)) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            linear -= lr * (m_lin / (1 - beta1**t)) / (np.sqrt(v_lin / (1 - beta2**t)) + eps)
            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            emb -= lr * (m_emb / (1 - beta1**t)) / (np.sqrt(v_emb / (1 - beta2**t)) + eps)
    return bias, linear, emb

def predict_acc(X, y, bias, linear, emb):
    n, d = X.shape
    k = emb.shape[2]
    lin_sum = np.zeros(n, np.float32)
    sum_v = np.zeros((n, k), np.float32)
    sum_sq_v = np.zeros(n, np.float32)
    for j in range(d):
        vals = X[:, j]
        lin_sum += linear[j, vals]
        vj = emb[j, vals]
        sum_v += vj
        sum_sq_v += np.sum(vj * vj, axis=1)
    inter = 0.5 * (np.sum(sum_v * sum_v, axis=1) - sum_sq_v)
    logits = bias + lin_sum + inter
    pred = (logits > 0).astype(np.int64)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    n = X.shape[0]
    # tuning split: last 20%
    n_tune = n // 5
    X_train, y_train = X[:-n_tune], y[:-n_tune]
    X_tune, y_tune = X[-n_tune:], y[-n_tune:]

    # hyperparameter grid
    grid = [
        {"k": 4, "lr": 0.03, "l2": 1e-4, "epochs": 20, "batch": 64},
        {"k": 8, "lr": 0.03, "l2": 1e-4, "epochs": 20, "batch": 64},
        {"k": 16, "lr": 0.03, "l2": 1e-4, "epochs": 20, "batch": 64},
        {"k": 8, "lr": 0.01, "l2": 1e-4, "epochs": 20, "batch": 64},
        {"k": 8, "lr": 0.1, "l2": 1e-4, "epochs": 20, "batch": 64},
        {"k": 8, "lr": 0.03, "l2": 0, "epochs": 20, "batch": 64},
        {"k": 8, "lr": 0.03, "l2": 1e-3, "epochs": 20, "batch": 64},
        {"k": 8, "lr": 0.03, "l2": 1e-4, "epochs": 10, "batch": 64},
        {"k": 8, "lr": 0.03, "l2": 1e-4, "epochs": 30, "batch": 64},
        {"k": 8, "lr": 0.03, "l2": 1e-4, "epochs": 20, "batch": 256},
    ]
    best_acc = -1
    best_params = None
    best_hp = None
    for i, hp in enumerate(grid):
        rng = np.random.default_rng(SEED + i + 1)
        bias, linear, emb = train_fm(X_train, y_train, hp["k"], hp["lr"], hp["l2"], hp["epochs"], hp["batch"], rng)
        acc = predict_acc(X_tune, y_tune, bias, linear, emb)
        if acc > best_acc:
            best_acc = acc
            best_hp = hp
            best_params = (bias, linear, emb)
    # retrain on full data with best hyperparameters
    rng = np.random.default_rng(SEED)
    bias, linear, emb = train_fm(X, y, best_hp["k"], best_hp["lr"], best_hp["l2"], best_hp["epochs"], best_hp["batch"], rng)
    k = best_hp["k"]
    # write weights
    # magic "FM21" = 0x464D3231
    magic = 0x464D3231
    header = struct.pack("<4i", magic, d, k, 2)
    out = header
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k < 1 || k > 64 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + (long)d * 256 * 4 + (long)d * 256 * k * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *emb = linear + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = (float *)malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = bias[0];
        float sum_sq_v = 0.0f;
        memset(sum_v, 0, sizeof(float) * k);
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * k;
            for (int u = 0; u < k; u++) {
                float ev = e[u];
                sum_v[u] += ev;
                sum_sq_v += ev * ev;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < k; u++) inter += sum_v[u] * sum_v[u];
        inter = 0.5f * (inter - sum_sq_v);
        logit += inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```