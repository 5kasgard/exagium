```hypothesis
Family: Factorization Machine (FM) with per-feature-value embeddings.
Why: Adult has 14 mixed-type features; FM captures pairwise interactions cheaply via low-rank embeddings (K=8), improving over linear without the cost of a full MLP or GBDT.
Failure: Dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2× label-linear.
```
```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes each of the 14 input bytes as a categorical value (0..255) with a learned embedding (size K)
and a linear weight. Interaction term: 0.5 * (sum(emb)^2 - sum(emb^2)). Binary classification via sigmoid.
Tunes lr and epochs on last 20% of train.in, then retrains on all data.
Exports: magic 0x464D3132, d, K, C; float32 linear[d][256], emb[d][256][K]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED = 1
LR_GRID = [0.01, 0.005, 0.001]
EPOCH_GRID = [10, 20, 30]
L2 = 1e-4
BATCH = 256


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fm_forward(linear, emb, X, d, K):
    """X: (n, d) uint8. Returns logits (n,)."""
    n = X.shape[0]
    lin = np.zeros(n, dtype=np.float32)
    emb_sum = np.zeros((n, K), dtype=np.float32)
    emb_sq_sum = np.zeros((n, K), dtype=np.float32)
    for j in range(d):
        v = X[:, j]
        lin += linear[j, v]
        e = emb[j, v, :]           # (n, K)
        emb_sum += e
        emb_sq_sum += e * e
    inter = 0.5 * np.sum(emb_sum * emb_sum - emb_sq_sum, axis=1)
    return lin + inter


def train_fm(X, y, d, K, lr, epochs, rng):
    n = X.shape[0]
    # linear: (d, 256), emb: (d, 256, K)
    linear = np.zeros((d, 256), dtype=np.float32)
    emb = (rng.uniform(-0.01, 0.01, (d, 256, K)) * math.sqrt(6.0 / (256 + K))).astype(np.float32)
    # Adam state
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx].astype(np.float32)
            # forward
            n_b = len(idx)
            lin = np.zeros(n_b, dtype=np.float32)
            emb_sum = np.zeros((n_b, K), dtype=np.float32)
            emb_sq_sum = np.zeros((n_b, K), dtype=np.float32)
            for j in range(d):
                v = xb[:, j]
                lin += linear[j, v]
                e = emb[j, v, :]
                emb_sum += e
                emb_sq_sum += e * e
            inter = 0.5 * np.sum(emb_sum * emb_sum - emb_sq_sum, axis=1)
            logits = lin + inter
            p = sigmoid(logits)
            # gradient of BCE: (p - y)
            grad = (p - yb).astype(np.float32)  # (n_b,)
            # gradients
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(emb)
            for j in range(d):
                v = xb[:, j]
                # linear gradient
                np.add.at(g_lin[j], v, grad)
                # embedding gradient
                # dL/de = grad * (emb_sum - e)  because d(inter)/de = emb_sum - e
                # we can compute per sample and accumulate
                # vectorized: for each sample, for each k: grad[i] * (emb_sum[i,k] - e[i,k])
                # then scatter-add to g_emb[j, v[i], k]
                # do it with a loop over K (small)
                for k in range(K):
                    g = grad * (emb_sum[:, k] - emb[j, v, k])
                    np.add.at(g_emb[j, :, k], v, g)
            # L2 regularization
            g_lin += L2 * linear
            g_emb += L2 * emb
            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * (g_lin * g_lin)
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * (g_emb * g_emb)
            m_lin_hat = m_lin / (1 - beta1 ** t)
            v_lin_hat = v_lin / (1 - beta2 ** t)
            m_emb_hat = m_emb / (1 - beta1 ** t)
            v_emb_hat = v_emb / (1 - beta2 ** t)
            linear -= lr * m_lin_hat / (np.sqrt(v_lin_hat) + 1e-8)
            emb -= lr * m_emb_hat / (np.sqrt(v_emb_hat) + 1e-8)
    return linear, emb


def evaluate(linear, emb, X, y, d, K):
    logits = fm_forward(linear, emb, X, d, K)
    pred = (logits > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = X_all.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_val = X_all[:split], X_all[split:]
    y_tr, y_val = y_all[:split], y_all[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_lr = LR_GRID[0]
    best_epochs = EPOCH_GRID[0]
    for lr in LR_GRID:
        for epochs in EPOCH_GRID:
            linear, emb = train_fm(X_tr, y_tr, d, K, lr, epochs, np.random.default_rng(SEED))
            acc = evaluate(linear, emb, X_val, y_val, d, K)
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_epochs = epochs
    # retrain on all data with best hyperparameters
    linear, emb = train_fm(X_all, y_all, d, K, best_lr, best_epochs, np.random.default_rng(SEED))
    # export
    magic = 0x464D3132  # "FM12"
    out = struct.pack("<4i", magic, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Weights format: uint32 magic=0x464D3132, d, K, C; float32 linear[d][256], emb[d][256][K]. */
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
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *linear = (const float *)(hd + 4);
    const float *emb = linear + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * K);
    float *emb_sq_sum = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float lin = 0.0f;
        memset(emb_sum, 0, sizeof(float) * K);
        memset(emb_sq_sum, 0, sizeof(float) * K);
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = e[kk];
                emb_sum[kk] += val;
                emb_sq_sum[kk] += val * val;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            inter += emb_sum[kk] * emb_sum[kk] - emb_sq_sum[kk];
        }
        inter *= 0.5f;
        float logit = lin + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```