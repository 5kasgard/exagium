```hypothesis
Family: label-fm (Factorization Machine).
Why: Adult income depends on feature interactions (e.g., education×occupation, marital×hours) which linear models miss. FM learns all pairwise interactions via low-rank embeddings (k=8), adding only ~130KB params and O(d*k) inference (~112 FMA/item).
Failure: If dev accuracy ≤ 0.8524 (label-linear) or ns/item ≥ 60ns, the interaction benefit doesn't justify complexity.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. 14 features × 256 values, binary FM with k=8 embeddings.
Tunes k∈{4,8,16}, lr∈{1e-3,3e-3} on last 20% of train, then retrains on all. Adam L2=1e-4, batch 64, epochs min(100, ceil(600000/n)).
Weights: int32 magic 0x464D0001, d, k, C; float32 bias, linear[d][256], embed[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
TUNE_K = [4, 8, 16]
TUNE_LR = [1e-3, 3e-3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fm_forward(X, bias, linear, embed):
    """X: (n, d) uint8. Returns scores (n,)"""
    n, d = X.shape
    k = embed.shape[2]
    # linear part
    lin = bias + np.sum(linear[np.arange(d), X], axis=1)  # (n,)
    # interaction part: 0.5 * ( (sum_v)^2 - sum_v_sq )
    v = embed[np.arange(d), X]  # (n, d, k)
    sum_v = v.sum(axis=1)       # (n, k)
    sum_v_sq = (v * v).sum(axis=1)  # (n, k)
    inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)  # (n,)
    return lin + inter


def fm_backward(X, y, bias, linear, embed, score):
    """Returns gradients (dbias, dlinear, dembed) for batch"""
    n, d = X.shape
    k = embed.shape[2]
    p = sigmoid(score)
    diff = (p - y).astype(np.float32)  # (n,)
    # dbias
    dbias = np.array([diff.sum()], dtype=np.float32)
    # dlinear
    dlinear = np.zeros_like(linear)
    for j in range(d):
        vals = X[:, j]
        np.add.at(dlinear[j], vals, diff)
    # dembed
    v = embed[np.arange(d), X]  # (n, d, k)
    sum_v = v.sum(axis=1)       # (n, k)
    # grad for embed[j, val] = diff * (sum_v - v[:, j])
    dembed = np.zeros_like(embed)
    for j in range(d):
        vals = X[:, j]
        factor = diff[:, None] * (sum_v - v[:, j])  # (n, k)
        np.add.at(dembed[j], vals, factor)
    return dbias, dlinear, dembed


def train_fm(X, y, k, lr, rng, epochs):
    n, d = X.shape
    bias = np.array([0.0], dtype=np.float32)
    linear = np.zeros((d, 256), dtype=np.float32)
    embed = (rng.uniform(-0.01, 0.01, (d, 256, k)) * math.sqrt(6.0 / (256 * k))).astype(np.float32)
    # Adam state
    mb, vb = np.zeros_like(bias), np.zeros_like(bias)
    ml, vl = np.zeros_like(linear), np.zeros_like(linear)
    me, ve = np.zeros_like(embed), np.zeros_like(embed)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            score = fm_forward(xb, bias, linear, embed)
            db, dl, de = fm_backward(xb, yb, bias, linear, embed, score)
            # L2
            dl += L2 * linear
            de += L2 * embed
            t += 1
            # Adam updates
            for param, grad, m, v in [(bias, db, mb, vb), (linear, dl, ml, vl), (embed, de, me, ve)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return bias, linear, embed


def evaluate(X, y, bias, linear, embed):
    score = fm_forward(X, bias, linear, embed)
    pred = (score > 0).astype(np.int64)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 14 and C == 2

    n = len(X)
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_params = -1, None, None

    for k in TUNE_K:
        for lr in TUNE_LR:
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))
            bias, linear, embed = train_fm(X[train_idx], y[train_idx], k, lr, rng, epochs)
            acc = evaluate(X[val_idx], y[val_idx], bias, linear, embed)
            if acc > best_acc:
                best_acc, best_cfg = acc, (k, lr)
                best_params = (bias.copy(), linear.copy(), embed.copy())

    # Retrain on all data
    k, lr = best_cfg
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    bias, linear, embed = train_fm(X, y, k, lr, rng, epochs)

    # Write weights
    magic = 0x464D0001
    header = struct.pack("<4i", magic, d, k, C)
    body = bias.astype("<f4").tobytes() + linear.astype("<f4").tobytes() + embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0/1). FM with k embeddings. */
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
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k < 1 || k > 64) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *embed = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v_sq = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float score = bias[0];
        memset(sum_v, 0, sizeof(float) * k);
        memset(sum_v_sq, 0, sizeof(float) * k);

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            const float *lin_j = linear + (long)j * 256;
            const float *emb_j = embed + (long)j * 256 * k;
            score += lin_j[val];
            for (int u = 0; u < k; u++) {
                float v = emb_j[(long)val * k + u];
                sum_v[u] += v;
                sum_v_sq[u] += v * v;
            }
        }
        for (int u = 0; u < k; u++) score += 0.5f * (sum_v[u] * sum_v[u] - sum_v_sq[u]);

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```