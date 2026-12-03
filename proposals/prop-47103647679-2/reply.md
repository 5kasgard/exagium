```hypothesis
Family: label-fm (Factorization Machine with small embeddings). 
Adult income prediction benefits from pairwise feature interactions (e.g., education × occupation, marital-status × relationship) that linear models miss. A factorization machine with k=4 embeddings per feature-value adds only ~18K parameters, trains in seconds, and computes inference in O(d*k) time. It should exceed label-linear's 0.8524 accuracy while staying well under its CPU cost. If dev accuracy ≤ 0.8524, the interaction gain is negligible for this dataset.
```
```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Encodes each feature as 256 categories; learns linear weight + k-dim embedding per category.
Output format: magic(0x464D0001), d, k, C, then float32 arrays:
  w0, W_lin[d*256], Emb[d*256*k]  (all little-endian)."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 256, 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fm_forward(x_idx, w0, W_lin, Emb, d, k):
    """x_idx: (batch, d) uint8. Returns logits (batch,)"""
    batch = x_idx.shape[0]
    lin = w0 + np.sum(W_lin[x_idx, np.arange(d)], axis=1)  # W_lin shape (d,256)
    # interaction: 0.5 * ( (sum v)^2 - sum v^2 )
    v = Emb[x_idx, np.arange(d)]          # (batch, d, k)
    sum_v = v.sum(axis=1)                 # (batch, k)
    sum_v2 = (v * v).sum(axis=1)          # (batch, k)
    inter = 0.5 * ((sum_v * sum_v).sum(axis=1) - sum_v2.sum(axis=1))
    return lin + inter


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    # parameters
    w0 = np.float32(0.0)
    W_lin = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    Emb = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_E, v_E = np.zeros_like(Emb), np.zeros_like(Emb)
    t = 0

    def compute_grad(xb, yb):
        """returns grad_w0, grad_W, grad_E for batch"""
        bsz = xb.shape[0]
        # forward
        logits = fm_forward(xb, w0, W_lin, Emb, d, K)
        p = sigmoid(logits)
        grad_logit = (p - yb).astype(np.float32)  # (b,)

        # linear gradients
        gw0 = grad_logit.mean()
        gW = np.zeros_like(W_lin)
        for j in range(d):
            np.add.at(gW[j], xb[:, j], grad_logit)
        gW /= bsz

        # embedding gradients
        gE = np.zeros_like(Emb)
        v = Emb[xb, np.arange(d)]                 # (b, d, k)
        sum_v = v.sum(axis=1)                     # (b, k)
        for j in range(d):
            vj = v[:, j]                          # (b, k)
            # d(inter)/d vj = (sum_v - vj) * grad_logit[:,None]
            coeff = grad_logit[:, None] * (sum_v - vj)   # (b, k)
            np.add.at(gE[j], xb[:, j], coeff)
        gE /= bsz
        return gw0, gW, gE

    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            gw0, gW, gE = compute_grad(xb, yb)

            # L2 on linear and embedding weights (not on bias)
            gW += L2 * W_lin
            gE += L2 * Emb

            t += 1
            # Adam updates
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # W_lin
            m_W = beta1 * m_W + (1 - beta1) * gW
            v_W = beta2 * v_W + (1 - beta2) * gW * gW
            W_lin -= LR * (m_W / (1 - beta1 ** t)) / (np.sqrt(v_W / (1 - beta2 ** t)) + eps)

            # Emb
            m_E = beta1 * m_E + (1 - beta1) * gE
            v_E = beta2 * v_E + (1 - beta2) * gE * gE
            Emb -= LR * (m_E / (1 - beta1 ** t)) / (np.sqrt(v_E / (1 - beta2 ** t)) + eps)

    # final validation accuracy (optional, for logging)
    val_logits = fm_forward(X_val, w0, W_lin, Emb, d, K)
    val_pred = (sigmoid(val_logits) > 0.5).astype(np.int64)
    val_acc = (val_pred == y_val).mean()
    print(f"val_acc={val_acc:.4f}", file=sys.stderr)

    # retrain on full data with same hyperparams (deterministic)
    # reinitialize with same seed
    rng = np.random.default_rng(SEED)
    w0 = np.float32(0.0)
    W_lin = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    Emb = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    m_w0 = v_w0 = 0.0
    m_W = v_W = np.zeros_like(W_lin)
    m_E = v_E = np.zeros_like(Emb)
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            gw0, gW, gE = compute_grad(xb, yb)
            gW += L2 * W_lin
            gE += L2 * Emb
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            m_W = beta1 * m_W + (1 - beta1) * gW
            v_W = beta2 * v_W + (1 - beta2) * gW * gW
            W_lin -= LR * (m_W / (1 - beta1 ** t)) / (np.sqrt(v_W / (1 - beta2 ** t)) + eps)
            m_E = beta1 * m_E + (1 - beta1) * gE
            v_E = beta2 * v_E + (1 - beta2) * gE * gE
            Emb -= LR * (m_E / (1 - beta1 ** t)) / (np.sqrt(v_E / (1 - beta2 ** t)) + eps)

    # write weights
    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += Emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label-fm.
 * ./infer weights.bin in.rec N
 * Weights format: magic(0x464D0001), d, k, C, float32 w0, W_lin[d*256], Emb[d*256*k].
 * Input: each record d bytes. Output: one byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0 || d > 256 || k > 64) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W_lin = p + 1;
    const float *Emb = W_lin + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v2 = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // linear part
        float logit = w0;
        for (int j = 0; j < d; j++) logit += W_lin[j * 256 + xi[j]];

        // interaction part: 0.5 * ( (sum v)^2 - sum v^2 )
        memset(sum_v, 0, k * sizeof(float));
        memset(sum_v2, 0, k * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *v = Emb + ((long)j * 256 + xi[j]) * k;
            for (int u = 0; u < k; u++) {
                float val = v[u];
                sum_v[u] += val;
                sum_v2[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < k; u++) inter += sum_v[u] * sum_v[u] - sum_v2[u];
        logit += 0.5f * inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_v);
    free(sum_v2);
    return 0;
}
```