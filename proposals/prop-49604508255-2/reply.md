```hypothesis
Factorization Machine (FM) with shared embeddings for pairwise interactions and class-specific linear terms. Captures feature interactions in O(d*k) time (d=14, k=8) so it should beat label-linear (0.8524) on Adult's mixed ordinal/categorical data while staying fast. If dev accuracy ≤ 0.8524 or ns/item > 100, the family is not worthwhile.
```

```python
"""Factorization Machine for tabular label tasks: linear + pairwise dot products via shared embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, uses tuning split (last 20%) for early stopping, then retrains on all data.
Weights format: magic 0x464D0001, d, k, C; float32 b[C], w[C][d][256], v[d][256][k] (all little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 8                 # embedding dimension
LR = 0.01
L2 = 1e-4
BATCH = 256
MAX_EPOCHS = 20
TUNE_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def accuracy(scores, y):
    return np.mean(np.argmax(scores, axis=1) == y)

def forward(X, b, w, v, k):
    n, d = X.shape
    # linear part per class
    lin = np.zeros((n, 2), dtype=np.float32)
    for c in range(2):
        for j in range(d):
            lin[:, c] += w[c, j, X[:, j]]
        lin[:, c] += b[c]
    # interaction part (shared)
    S = np.zeros((n, k), dtype=np.float32)
    self_sum = np.zeros(n, dtype=np.float32)
    for j in range(d):
        vj = v[j, X[:, j]]          # (n, k)
        S += vj
        self_sum += np.sum(vj * vj, axis=1)
    sum_sq = np.sum(S * S, axis=1)
    inter = 0.5 * (sum_sq - self_sum)   # (n,)
    scores = lin + inter[:, None]
    return scores

def train_epoch(X, y, b, w, v, k, lr, l2, batch, rng, opt_state):
    n = X.shape[0]
    order = rng.permutation(n)
    for s in range(0, n, batch):
        idx = order[s:s + batch]
        xb, yb = X[idx], y[idx]
        bsz = len(yb)
        # forward
        lin = np.zeros((bsz, 2), dtype=np.float32)
        for c in range(2):
            for j in range(d):
                lin[:, c] += w[c, j, xb[:, j]]
            lin[:, c] += b[c]
        S = np.zeros((bsz, k), dtype=np.float32)
        self_sum = np.zeros(bsz, dtype=np.float32)
        for j in range(d):
            vj = v[j, xb[:, j]]
            S += vj
            self_sum += np.sum(vj * vj, axis=1)
        sum_sq = np.sum(S * S, axis=1)
        inter = 0.5 * (sum_sq - self_sum)
        scores = lin + inter[:, None]
        # softmax gradient
        scores -= scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        probs[np.arange(bsz), yb] -= 1.0
        probs /= bsz
        # gradients
        g_b = probs.sum(axis=0)                     # (2,)
        g_w = np.zeros_like(w)                      # (2, d, 256)
        g_v = np.zeros_like(v)                      # (d, 256, k)
        for c in range(2):
            gc = probs[:, c]                        # (bsz,)
            for j in range(d):
                # linear weight gradient
                np.add.at(g_w[c, j], xb[:, j], gc)
                # embedding gradient: inter part
                # d inter / d v_{j,val} = (S - v_{j,val})_l
                # So for each example, add gc * (S - vj) to g_v[j, val]
                vj = v[j, xb[:, j]]                # (bsz, k)
                diff = S - vj                       # (bsz, k)
                # g_v[j, val, l] += sum_{i: xb[i,j]=val} gc[i] * diff[i, l]
                # We can do a loop over k (small) and use np.add.at
                for l in range(k):
                    np.add.at(g_v[j, :, l], xb[:, j], gc * diff[:, l])
        # L2 regularization
        g_w += l2 * w
        g_v += l2 * v
        # Adam update
        t = opt_state['t'] + 1
        opt_state['t'] = t
        beta1, beta2 = 0.9, 0.999
        eps = 1e-8
        # b
        m, v_adam = opt_state['m_b'], opt_state['v_b']
        m = beta1 * m + (1 - beta1) * g_b
        v_adam = beta2 * v_adam + (1 - beta2) * g_b * g_b
        m_hat = m / (1 - beta1 ** t)
        v_hat = v_adam / (1 - beta2 ** t)
        b -= lr * m_hat / (np.sqrt(v_hat) + eps)
        opt_state['m_b'], opt_state['v_b'] = m, v_adam
        # w
        m, v_adam = opt_state['m_w'], opt_state['v_w']
        m = beta1 * m + (1 - beta1) * g_w
        v_adam = beta2 * v_adam + (1 - beta2) * g_w * g_w
        m_hat = m / (1 - beta1 ** t)
        v_hat = v_adam / (1 - beta2 ** t)
        w -= lr * m_hat / (np.sqrt(v_hat) + eps)
        opt_state['m_w'], opt_state['v_w'] = m, v_adam
        # v
        m, v_adam = opt_state['m_v'], opt_state['v_v']
        m = beta1 * m + (1 - beta1) * g_v
        v_adam = beta2 * v_adam + (1 - beta2) * g_v * g_v
        m_hat = m / (1 - beta1 ** t)
        v_hat = v_adam / (1 - beta2 ** t)
        v -= lr * m_hat / (np.sqrt(v_hat) + eps)
        opt_state['m_v'], opt_state['v_v'] = m, v_adam

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    global d
    d = X.shape[1]
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)

    # split tuning (last 20%)
    n = X.shape[0]
    tune_size = int(n * TUNE_FRAC)
    train_X, tune_X = X[:-tune_size], X[-tune_size:]
    train_y, tune_y = y[:-tune_size], y[-tune_size:]

    # init
    b = np.zeros(2, dtype=np.float32)
    w = np.zeros((2, d, 256), dtype=np.float32)
    v = (rng.normal(0, 0.01, (d, 256, K)).astype(np.float32))
    opt_state = {
        't': 0,
        'm_b': np.zeros_like(b), 'v_b': np.zeros_like(b),
        'm_w': np.zeros_like(w), 'v_w': np.zeros_like(w),
        'm_v': np.zeros_like(v), 'v_v': np.zeros_like(v),
    }

    best_acc = -1.0
    best_params = None
    best_epoch = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        train_epoch(train_X, train_y, b, w, v, K, LR, L2, BATCH, rng, opt_state)
        scores = forward(tune_X, b, w, v, K)
        acc = accuracy(scores, tune_y)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_params = (b.copy(), w.copy(), v.copy())

    # retrain on full data for best_epoch epochs
    b, w, v = best_params
    opt_state = {
        't': 0,
        'm_b': np.zeros_like(b), 'v_b': np.zeros_like(b),
        'm_w': np.zeros_like(w), 'v_w': np.zeros_like(w),
        'm_v': np.zeros_like(v), 'v_v': np.zeros_like(v),
    }
    for epoch in range(best_epoch):
        train_epoch(X, y, b, w, v, K, LR, L2, BATCH, rng, opt_state)

    # write weights
    magic = 0x464D0001
    header = struct.pack("<4i", magic, d, K, C)
    out = header
    out += b.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax of two logits).
 * Weights: magic 0x464D0001, int32 d, K, C; float32 b[C], w[C][d][256], v[d][256][K]. */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (2L + 2L * d * 256L + (long)d * 256L * K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *b = p; p += 2;
    const float *w = p; p += 2L * d * 256L;
    const float *v = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * 2);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* linear part */
        for (int c = 0; c < 2; c++) {
            scores[c] = b[c];
            for (int j = 0; j < d; j++) {
                scores[c] += w[(long)c * d * 256 + j * 256 + xi[j]];
            }
        }

        /* interaction part (shared) */
        for (int l = 0; l < K; l++) S[l] = 0.0f;
        float self_sum = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *vj = v + ((long)j * 256 + xi[j]) * K;
            for (int l = 0; l < K; l++) S[l] += vj[l];
            for (int l = 0; l < K; l++) self_sum += vj[l] * vj[l];
        }
        float sum_sq = 0.0f;
        for (int l = 0; l < K; l++) sum_sq += S[l] * S[l];
        float inter = 0.5f * (sum_sq - self_sum);
        scores[0] += inter;
        scores[1] += inter;

        /* argmax */
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```