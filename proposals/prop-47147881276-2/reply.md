```hypothesis
Family: label-fm (factorization machine with pairwise interactions).
Why: Captures feature interactions (e.g., education × occupation) crucial for Adult, while factorized form keeps inference O(d·k) with k=8, between label-linear and label-mlp16 cost.
Failure: If dev accuracy ≤ 0.8524 or Ir/item > 2000 (slower than label-mlp16).
```

```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Tunes embedding dim k on last 20% of train.in, then trains on all.
Exports: magic 0x464D3132, d, k, C, bias, linear[d][256], embed[d][256][k] (float32)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K_CANDIDATES = [4, 8, 16]  # tune on validation split

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def train_fm(X, y, k, rng, n_epochs):
    n, d = X.shape
    # parameters: bias, linear[d][256], embed[d][256][k]
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), np.float32)
    embed = (rng.uniform(-0.01, 0.01, (d, 256, k)) * math.sqrt(6.0 / k)).astype(np.float32)
    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    t = 0
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            lin_part = bias + np.sum(linear[np.arange(d), xb.T], axis=0)  # (batch,)
            sum_v = np.zeros((len(yb), k), np.float32)
            sum_v_sq = np.zeros((len(yb), k), np.float32)
            for j in range(d):
                v = embed[j, xb[:, j]]  # (batch, k)
                sum_v += v
                sum_v_sq += v * v
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
            logit = lin_part + inter
            p = sigmoid(logit)
            grad = (p - yb).astype(np.float32)  # (batch,)
            # gradients
            g_bias = grad.mean()
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(embed)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_lin[j], vals, grad)
                v = embed[j, vals]  # (batch, k)
                # d(inter)/d v = sum_v - v
                dv = grad[:, None] * (sum_v - v)  # (batch, k)
                np.add.at(g_emb[j], vals, dv)
            # L2 regularization
            g_lin += L2 * linear
            g_emb += L2 * embed
            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            bias -= LR * (m_bias / (1 - 0.9 ** t)) / (math.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            linear -= LR * (m_lin / (1 - 0.9 ** t)) / (np.sqrt(v_lin / (1 - 0.999 ** t)) + 1e-8)
            # embed
            m_emb = 0.9 * m_emb + 0.1 * g_emb
            v_emb = 0.999 * v_emb + 0.001 * g_emb * g_emb
            embed -= LR * (m_emb / (1 - 0.9 ** t)) / (np.sqrt(v_emb / (1 - 0.999 ** t)) + 1e-8)
    return bias, linear, embed

def eval_fm(X, y, bias, linear, embed):
    n, d = X.shape
    k = embed.shape[2]
    lin_part = bias + np.sum(linear[np.arange(d), X.T], axis=0)
    sum_v = np.zeros((n, k), np.float32)
    sum_v_sq = np.zeros((n, k), np.float32)
    for j in range(d):
        v = embed[j, X[:, j]]
        sum_v += v
        sum_v_sq += v * v
    inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
    logit = lin_part + inter
    pred = (logit > 0).astype(np.int64)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    n = len(X)
    n_train = int(0.8 * n)
    # validation split (last 20% in file order)
    X_tr, y_tr = X[:n_train], y[:n_train]
    X_va, y_va = X[n_train:], y[n_train:]
    best_k, best_acc = 8, -1.0
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
    for k in K_CANDIDATES:
        bias, linear, embed = train_fm(X_tr, y_tr, k, rng, n_epochs)
        acc = eval_fm(X_va, y_va, bias, linear, embed)
        if acc > best_acc:
            best_acc, best_k = acc, k
    # retrain on full data with best_k
    bias, linear, embed = train_fm(X, y, best_k, rng, min(MAX_EPOCHS, math.ceil(SAMPLES / n)))
    # write weights
    k = best_k
    out = struct.pack("<4i", 0x464D3132, d, k, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d < 1 || k < 1 || k > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *embed = linear + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v_sq = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = bias;
        for (int f = 0; f < k; f++) { sum_v[f] = 0.0f; sum_v_sq[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += linear[(long)j * 256 + v];
            const float *ev = embed + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float val = ev[f];
                sum_v[f] += val;
                sum_v_sq[f] += val * val;
            }
        }
        for (int f = 0; f < k; f++) logit += 0.5f * (sum_v[f] * sum_v[f] - sum_v_sq[f]);
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```