```hypothesis
Family: label-fm (Factorization Machine). Adult benefits from pairwise feature interactions (e.g., education × occupation) that a linear model misses. A rank-8 FM adds only ~30k parameters, trains fast with Adam, and at inference costs O(d·k) ≈ 14·8 = 112 FLOPs/item — comparable to label-linear. If it fails to beat label-linear, either interactions are negligible here or the rank is too small.
```
```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic 0x464D31, d, k, C (int32 each)
  bias (float32)
  linear[d*256] (float32)
  embed[d*256*k] (float32)
"""
import json, math, struct, sys

import numpy as np

# hyper-parameter grid searched on the last 20% of train.in (file order)
GRID = [
    {"k": 8, "lr": 0.01},
    {"k": 8, "lr": 0.03},
    {"k": 16, "lr": 0.01},
    {"k": 16, "lr": 0.03},
]
SEED = 1
L2 = 1e-4
BATCH = 64
EPOCHS = 30          # fixed for all grid points
SAMPLES = 600000     # max samples seen (like label-linear)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fm_forward(X, bias, linear, embed, k):
    """X: (n, d) uint8. Returns logits (n,)."""
    n, d = X.shape
    lin = bias + np.sum(linear[X.ravel()].reshape(n, d), axis=1)
    emb = embed[X.ravel()].reshape(n, d, k)
    sum_emb = emb.sum(axis=1)
    sum_emb_sq = (emb * emb).sum(axis=1)
    inter = 0.5 * ((sum_emb * sum_emb).sum(axis=1) - sum_emb_sq.sum(axis=1))
    return lin + inter


def train_fm(X_tr, y_tr, X_val, y_val, k, lr, rng):
    n, d = X_tr.shape
    bias = 0.0
    linear = np.zeros(d * 256, dtype=np.float32)
    embed = rng.normal(0, 0.01, size=(d * 256, k)).astype(np.float32)

    # Adam state
    m_bias = v_bias = 0.0
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(embed)
    v_emb = np.zeros_like(embed)
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            bsz = len(yb)

            # forward
            lin_part = bias + np.sum(linear[xb.ravel()].reshape(bsz, d), axis=1)
            emb_batch = embed[xb.ravel()].reshape(bsz, d, k)
            sum_emb = emb_batch.sum(axis=1)
            sum_emb_sq = (emb_batch * emb_batch).sum(axis=1)
            inter = 0.5 * ((sum_emb * sum_emb).sum(axis=1) - sum_emb_sq.sum(axis=1))
            logit = lin_part + inter
            p = sigmoid(logit)

            # gradient of BCE
            grad_logit = (p - yb).astype(np.float32) / bsz

            # bias
            g_bias = grad_logit.sum()
            # linear
            g_lin = np.zeros_like(linear)
            np.add.at(g_lin, xb.ravel(), grad_logit.repeat(d))
            # embed
            g_emb = np.zeros_like(embed)
            # sum_emb term: grad_logit[:,None] * sum_emb
            # sum_emb_sq term: -grad_logit[:,None] * emb_batch
            # combined: for each feature, grad_logit * (sum_emb - emb_batch)
            diff = grad_logit[:, None] * (sum_emb[:, None, :] - emb_batch)  # (bsz, d, k)
            np.add.at(g_emb, xb.ravel(), diff.reshape(-1, k))

            # L2
            g_lin += L2 * linear
            g_emb += L2 * embed

            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= lr * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            linear -= lr * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)
            # embed
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            embed -= lr * (m_emb / (1 - beta1 ** t)) / (np.sqrt(v_emb / (1 - beta2 ** t)) + eps)

    # validation accuracy
    logit_val = fm_forward(X_val, bias, linear, embed, k)
    pred_val = (sigmoid(logit_val) > 0.5).astype(np.int64)
    acc = (pred_val == y_val).mean()
    return bias, linear, embed, acc


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = len(y)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_bias = best_linear = best_embed = None

    for hp in GRID:
        k = hp["k"]
        lr = hp["lr"]
        bias, linear, embed, acc = train_fm(X_tr, y_tr, X_val, y_val, k, lr, rng)
        if acc > best_acc:
            best_acc = acc
            best_params = hp
            best_bias, best_linear, best_embed = bias, linear, embed

    # retrain on all data with best hyperparameters
    rng = np.random.default_rng(SEED)  # reset seed for exact reproducibility
    bias, linear, embed, _ = train_fm(X, y, X_val[:1], y_val[:1], best_params["k"], best_params["lr"], rng)

    # write weights.bin
    k = best_params["k"]
    out = struct.pack("<4i", 0x464D31, d, k, C)
    out += struct.pack("<f", bias)
    out += best_linear.astype("<f4").tobytes()
    out += best_embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   magic 0x464D31, d, k, C (int32 each)
 *   bias (float32)
 *   linear[d*256] (float32)
 *   embed[d*256*k] (float32)
 */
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
    if (C != 2 || d <= 0 || k <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16L + 4L + 4L * d * 256L + 4L * d * 256L * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *embed = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = calloc(k, sizeof(float));
    float *sum_emb_sq = calloc(k, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float lin = bias[0];
        memset(sum_emb, 0, k * sizeof(float));
        memset(sum_emb_sq, 0, k * sizeof(float));

        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            lin += linear[idx];
            const float *e = embed + (long)idx * k;
            for (int l = 0; l < k; l++) {
                float v = e[l];
                sum_emb[l] += v;
                sum_emb_sq[l] += v * v;
            }
        }
        float inter = 0.0f;
        for (int l = 0; l < k; l++) {
            float s = sum_emb[l];
            inter += s * s - sum_emb_sq[l];
        }
        inter *= 0.5f;
        float logit = lin + inter;
        float p1 = 1.0f / (1.0f + expf(-logit));
        unsigned char cls = (p1 > 0.5f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```