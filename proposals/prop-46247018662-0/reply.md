```hypothesis
The label-fm family implements a Factorization Machine with per-feature-value linear weights and
low-rank latent vectors (rank K=8). It captures pairwise feature interactions crucial for tabular
data (e.g., education×occupation) while maintaining O(d²K) inference cost (~800 FLOPs/item),
faster than MLPs. On Adult, FMs typically match GBDT accuracy. If dev accuracy ≤0.855, the
interaction modeling is insufficient.
```

```python
"""Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses K on last 20% of train, then trains on all.
Weights: magic 0x464D3130, d, K, C=2; float32 w0, T_lin[d*256], T_lat[d*256*K]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K_CANDIDATES = [4, 6, 8, 10]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_fm(X, y, K, rng, epochs, batch_size):
    n, d = X.shape
    # params
    w0 = np.float32(0.0)
    W_lin = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_W, v_W = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            Xb, yb = X[idx], y[idx]
            bsz = len(yb)
            # forward
            # linear part
            lin = w0 + np.sum(W_lin[np.arange(d), Xb.T], axis=0)  # (bsz,)
            # interaction part via sum_V trick
            V_batch = V[np.arange(d), Xb.T]  # (d, bsz, K)
            sum_V = np.sum(V_batch, axis=0)  # (bsz, K)
            sum_V_sq = np.sum(V_batch ** 2, axis=0)  # (bsz, K)
            inter = 0.5 * np.sum(sum_V ** 2 - sum_V_sq, axis=1)  # (bsz,)
            score = lin + inter
            p = 1.0 / (1.0 + np.exp(-score))
            g = (p - yb).astype(np.float32)  # (bsz,)
            # gradients
            gw0 = np.sum(g) + L2 * w0
            gW = np.zeros_like(W_lin)
            for j in range(d):
                np.add.at(gW[j], Xb[:, j], g)
            gW += L2 * W_lin
            gV = np.zeros_like(V)
            diff = sum_V[:, None, :] - V_batch.transpose(1, 0, 2)  # (bsz, d, K)
            grad_V_batch = g[:, None, None] * diff  # (bsz, d, K)
            for j in range(d):
                np.add.at(gV[j], Xb[:, j], grad_V_batch[:, j, :])
            gV += L2 * V
            # Adam update
            t += 1
            # w0
            m_w0 = 0.9 * m_w0 + 0.1 * gw0
            v_w0 = 0.999 * v_w0 + 0.001 * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - 0.9 ** t)) / (np.sqrt(v_w0 / (1 - 0.999 ** t)) + 1e-8)
            # W_lin
            m_W = 0.9 * m_W + 0.1 * gW
            v_W = 0.999 * v_W + 0.001 * gW * gW
            W_lin -= LR * (m_W / (1 - 0.9 ** t)) / (np.sqrt(v_W / (1 - 0.999 ** t)) + 1e-8)
            # V
            m_V = 0.9 * m_V + 0.1 * gV
            v_V = 0.999 * v_V + 0.001 * gV * gV
            V -= LR * (m_V / (1 - 0.9 ** t)) / (np.sqrt(v_V / (1 - 0.999 ** t)) + 1e-8)
    return w0, W_lin, V


def eval_fm(X, y, w0, W_lin, V):
    n, d = X.shape
    lin = w0 + np.sum(W_lin[np.arange(d), X.T], axis=0)
    V_batch = V[np.arange(d), X.T]
    sum_V = np.sum(V_batch, axis=0)
    sum_V_sq = np.sum(V_batch ** 2, axis=0)
    inter = 0.5 * np.sum(sum_V ** 2 - sum_V_sq, axis=1)
    score = lin + inter
    pred = (score > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / max(1, len(X_tr))))
    best_K, best_acc = K_CANDIDATES[0], -1.0
    for K in K_CANDIDATES:
        rng = np.random.default_rng(SEED + K)
        w0, W_lin, V = train_fm(X_tr, y_tr, K, rng, epochs, BATCH)
        acc = eval_fm(X_val, y_val, w0, W_lin, V)
        if acc > best_acc:
            best_acc, best_K = acc, K
    # final training on all data
    rng = np.random.default_rng(SEED)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    w0, W_lin, V = train_fm(X, y, best_K, rng, epochs_full, BATCH)
    # write weights
    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, best_K, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = 1L + (long)d * 256 + (long)d * 256 * K;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *T_lin = p + 1;
    const float *T_lat = p + 1 + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *lat = malloc(sizeof(float) * d * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = w0;
        for (int j = 0; j < d; j++) {
            score += T_lin[(long)j * 256 + xi[j]];
        }
        for (int j = 0; j < d; j++) {
            const float *v = T_lat + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) lat[(long)j * K + kk] = v[kk];
        }
        for (int i1 = 0; i1 < d; i1++) {
            for (int i2 = i1 + 1; i2 < d; i2++) {
                float *v1 = lat + (long)i1 * K;
                float *v2 = lat + (long)i2 * K;
                for (int kk = 0; kk < K; kk++) score += v1[kk] * v2[kk];
            }
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```