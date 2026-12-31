```hypothesis
Propose a Factorization Machine (FM) with per-feature-value embeddings (dimension 8). FMs model all pairwise interactions via low-rank dot products, which are crucial for tabular data like Adult (e.g., education × occupation). The model stays tiny (~32k params) and inference is O(d·k) with d=14, k=8. We expect dev accuracy > 0.857 (beating label-linear's 0.8524) at similar CPU cost. If dev accuracy ≤ 0.8524, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with byte features.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x464D31, d, k, C
  float32 w0
  float32 linear[d*256]
  float32 embed[d*256*k]  (row-major: feature, value, factor)
"""
import json, math, struct, sys

import numpy as np

# Hyper-parameters (tuned on last 20% of train.in)
SEED = 1
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.005, 0.001]
L2_CHOICES = [1e-4, 1e-5]
BATCH = 256
TUNE_EPOCHS = 5
FINAL_EPOCHS = 20
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_tune(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_size = int(n * tune_frac)
    return (X[:-tune_size], y[:-tune_size]), (X[-tune_size:], y[-tune_size:])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def forward(X_idx, w0, L, E, k):
    """X_idx: (n, d) uint8. Returns scores (n,)"""
    n, d = X_idx.shape
    # linear part
    lin = w0 + L[np.arange(d), X_idx.T].sum(axis=0)  # (n,)
    # FM pairwise part
    # gather embeddings: (n, d, k)
    emb = E[np.arange(d), X_idx.T].transpose(1, 0, 2)
    sum_emb = emb.sum(axis=1)                 # (n, k)
    sum_emb_sq = (emb * emb).sum(axis=1)      # (n, k)
    pairwise = 0.5 * ((sum_emb * sum_emb - sum_emb_sq).sum(axis=1))
    return lin + pairwise


def loss_grad(X_idx, y, w0, L, E, k, l2):
    n, d = X_idx.shape
    # forward
    emb = E[np.arange(d), X_idx.T].transpose(1, 0, 2)  # (n, d, k)
    sum_emb = emb.sum(axis=1)                 # (n, k)
    sum_emb_sq = (emb * emb).sum(axis=1)      # (n, k)
    lin = w0 + L[np.arange(d), X_idx.T].sum(axis=0)
    pairwise = 0.5 * ((sum_emb * sum_emb - sum_emb_sq).sum(axis=1))
    score = lin + pairwise
    p = sigmoid(score)
    # BCE gradient
    dp = (p - y).astype(np.float32)           # (n,)
    # gradients
    dw0 = dp.mean()
    # linear weights: for each feature j, value v, gradient = mean(dp * indicator)
    dL = np.zeros_like(L)
    for j in range(d):
        vals = X_idx[:, j]
        np.add.at(dL[j], vals, dp)
    dL /= n
    dL += 2 * l2 * L
    # embeddings
    dE = np.zeros_like(E)
    # d(pairwise)/d emb_{j,v,f} = dp * (sum_emb_f - emb_{j,v,f})
    # vectorized over batch
    for j in range(d):
        vals = X_idx[:, j]
        emb_j = emb[:, j, :]                  # (n, k)
        grad_emb = dp[:, None] * (sum_emb - emb_j)  # (n, k)
        for f in range(k):
            np.add.at(dE[j, :, f], vals, grad_emb[:, f])
    dE /= n
    dE += 2 * l2 * E
    return dw0, dL, dE, (p > 0.5).astype(np.int64)


def train_fm(X_tr, y_tr, X_val, y_val, k, lr, l2, epochs):
    n, d = X_tr.shape
    rng = np.random.default_rng(SEED)
    # init
    w0 = 0.0
    L = (rng.normal(0, 0.01, (d, 256))).astype(np.float32)
    E = (rng.normal(0, 0.01, (d, 256, k))).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_L, v_L = np.zeros_like(L), np.zeros_like(L)
    m_E, v_E = np.zeros_like(E), np.zeros_like(E)
    t = 0
    best_acc = -1
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            t += 1
            dw0, dL, dE, _ = loss_grad(Xb, yb, w0, L, E, k, l2)
            # Adam updates
            m_w0 = BETA1 * m_w0 + (1 - BETA1) * dw0
            v_w0 = BETA2 * v_w0 + (1 - BETA2) * dw0 * dw0
            m_hat = m_w0 / (1 - BETA1 ** t)
            v_hat = v_w0 / (1 - BETA2 ** t)
            w0 -= lr * m_hat / (np.sqrt(v_hat) + EPS)

            m_L = BETA1 * m_L + (1 - BETA1) * dL
            v_L = BETA2 * v_L + (1 - BETA2) * dL * dL
            m_hat = m_L / (1 - BETA1 ** t)
            v_hat = v_L / (1 - BETA2 ** t)
            L -= lr * m_hat / (np.sqrt(v_hat) + EPS)

            m_E = BETA1 * m_E + (1 - BETA1) * dE
            v_E = BETA2 * v_E + (1 - BETA2) * dE * dE
            m_hat = m_E / (1 - BETA1 ** t)
            v_hat = v_E / (1 - BETA2 ** t)
            E -= lr * m_hat / (np.sqrt(v_hat) + EPS)
        # validation
        score = forward(X_val, w0, L, E, k)
        pred = (score > 0).astype(np.int64)
        acc = (pred == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = (w0.copy(), L.copy(), E.copy())
    return best_params, best_acc


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # split tuning (last 20%)
    (X_tr, y_tr), (X_val, y_val) = split_tune(X, y)

    best_overall = None
    best_acc = -1
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                params, acc = train_fm(X_tr, y_tr, X_val, y_val, k, lr, l2, TUNE_EPOCHS)
                if acc > best_acc:
                    best_acc = acc
                    best_overall = (k, lr, l2, params)
    k, lr, l2, (w0, L, E) = best_overall
    # final training on all data
    final_params, _ = train_fm(X, y, X_val, y_val, k, lr, l2, FINAL_EPOCHS)
    w0, L, E = final_params

    # write weights.bin
    magic = 0x464D31
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", w0)
    out += L.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for tabular label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (feature indices 0..255). Output: 1 byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k <= 0 || k > 64 || d <= 0 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *L = p + 1;
    const float *E = L + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = (float *)malloc(sizeof(float) * k);
    float *sum_emb_sq = (float *)malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float score = w0;
        // linear part
        for (int j = 0; j < d; j++) {
            score += L[j * 256 + xi[j]];
        }
        // FM pairwise part
        for (int f = 0; f < k; f++) {
            sum_emb[f] = 0.0f;
            sum_emb_sq[f] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            const float *emb = E + ((long)j * 256 + xi[j]) * k;
            for (int f = 0; f < k; f++) {
                float v = emb[f];
                sum_emb[f] += v;
                sum_emb_sq[f] += v * v;
            }
        }
        for (int f = 0; f < k; f++) {
            score += 0.5f * (sum_emb[f] * sum_emb[f] - sum_emb_sq[f]);
        }

        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```