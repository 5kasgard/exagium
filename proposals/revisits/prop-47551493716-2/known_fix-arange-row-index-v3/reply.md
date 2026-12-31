```hypothesis
Factorization Machines (FM) with a small embedding dimension (k=8) capture pairwise feature interactions
efficiently, improving over linear models on tabular data with mixed categorical/numeric features.
The adult dataset has known interactions (e.g., education × occupation). FM inference is O(d·k) =
14·8 = 112 multiply-adds, much cheaper than an MLP. If dev accuracy does not exceed label-linear
(0.8524) or cost exceeds label-mlp16, the family is not worthwhile.
```
```python
"""Factorization Machine family for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Trains an FM: w0 + sum_i w_i[x_i] + sum_f 0.5*( (sum_i v_{i,x_i,f})^2 - sum_i v_{i,x_i,f}^2 ).
Tunes embedding dimension k on last 20% of train.in (file order), then retrains on all data.
Exports: int32 magic 0x464D3100, d, k, C; float32 w[d][256], V[d][256][k], w0."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 1e-2, 1e-5, 256, 20
K_CHOICES = [4, 8, 16]  # embedding dimensions to try


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, w, V, w0, k):
    """X: (B, d) uint8. Returns scores (B,)"""
    B, d = X.shape
    # linear part
    lin = w[np.arange(d), X.T].T.sum(axis=1)  # (B,)
    # interaction part
    emb = V[np.arange(d), X.T].T  # (B, d, k)
    sum_emb = emb.sum(axis=1)          # (B, k)
    sum_sq_emb = (emb * emb).sum(axis=1)  # (B, k)
    inter = 0.5 * ((sum_emb * sum_emb - sum_sq_emb).sum(axis=1))  # (B,)
    return w0 + lin + inter


def fm_backward(X, y, w, V, w0, k, lr, l2, m_w, v_w, m_V, v_V, m_w0, v_w0, t):
    """One Adam step on a batch. Returns updated params and moments."""
    B, d = X.shape
    # forward with intermediates
    lin_vals = w[np.arange(d), X.T].T          # (B, d)
    emb = V[np.arange(d), X.T].T               # (B, d, k)
    sum_emb = emb.sum(axis=1)                  # (B, k)
    score = w0 + lin_vals.sum(axis=1) + 0.5 * ((sum_emb * sum_emb - (emb * emb).sum(axis=1)).sum(axis=1))
    p = 1.0 / (1.0 + np.exp(-score))
    g = (p - y).astype(np.float32)             # (B,)

    # gradients
    g_w0 = g.mean()
    g_w = np.zeros_like(w)
    np.add.at(g_w, (np.arange(d)[:, None], X.T), g / B)  # (d, 256)
    g_w += l2 * w

    # g_V: (B, d, k) = g[:,None,None] * (sum_emb[:,None,:] - emb)
    g_V = g[:, None, None] * (sum_emb[:, None, :] - emb)  # (B, d, k)
    g_V = g_V.mean(axis=0) + l2 * V                       # (d, 256, k) after scatter mean
    # The above mean is over B, but we need to scatter-add per (i, val) then divide by B.
    # Let's do it properly with np.add.at:
    g_V = np.zeros_like(V)
    np.add.at(g_V, (np.arange(d)[:, None], X.T, slice(None)), (g[:, None, None] * (sum_emb[:, None, :] - emb)) / B)
    g_V += l2 * V

    # Adam updates
    t += 1
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for param, grad, m, v in [
        (w0, g_w0, m_w0, v_w0),
        (w, g_w, m_w, v_w),
        (V, g_V, m_V, v_V),
    ]:
        m *= beta1; m += (1 - beta1) * grad
        v *= beta2; v += (1 - beta2) * grad * grad
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return w, V, w0, m_w, v_w, m_V, v_V, m_w0, v_w0, t


def evaluate(X, y, w, V, w0, k):
    score = fm_forward(X, w, V, w0, k)
    pred = (score > 0).astype(np.int64)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2

    # split: last 20% for tuning
    n = len(X)
    n_val = n // 5
    X_tr, y_tr = X[:-n_val], y[:-n_val]
    X_val, y_val = X[-n_val:], y[-n_val:]

    rng = np.random.default_rng(SEED)
    best_k, best_acc = K_CHOICES[0], -1.0
    best_params = None

    for k in K_CHOICES:
        # init
        w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
        V = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
        w0 = np.float32(0.0)
        m_w = np.zeros_like(w); v_w = np.zeros_like(w)
        m_V = np.zeros_like(V); v_V = np.zeros_like(V)
        m_w0 = np.float32(0.0); v_w0 = np.float32(0.0)
        t = 0

        for epoch in range(MAX_EPOCHS):
            order = rng.permutation(len(X_tr))
            for s in range(0, len(X_tr), BATCH):
                idx = order[s:s + BATCH]
                w, V, w0, m_w, v_w, m_V, v_V, m_w0, v_w0, t = fm_backward(
                    X_tr[idx], y_tr[idx], w, V, w0, k, LR, L2,
                    m_w, v_w, m_V, v_V, m_w0, v_w0, t)
        acc = evaluate(X_val, y_val, w, V, w0, k)
        if acc > best_acc:
            best_acc = acc
            best_k = k
            best_params = (w.copy(), V.copy(), w0)

    # retrain on full data with best_k
    k = best_k
    w, V, w0 = best_params
    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    m_w0 = np.float32(0.0); v_w0 = np.float32(0.0)
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            w, V, w0, m_w, v_w, m_V, v_V, m_w0, v_w0, t = fm_backward(
                X[idx], y[idx], w, V, w0, k, LR, L2,
                m_w, v_w, m_V, v_V, m_w0, v_w0, t)

    # write weights.bin
    magic = 0x464D3100  # "FM1\0"
    out = struct.pack("<4i", magic, d, k, C)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += np.array([w0], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index 0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k <= 0 || d <= 0 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * ( (long)d * 256 + (long)d * 256 * k + 1 );
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *w = (const float *)(hd + 4);
    const float *V = w + (long)d * 256;
    const float *w0 = V + (long)d * 256 * k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float score = w0[0];
        // linear part
        for (int j = 0; j < d; j++) score += w[(long)j * 256 + xi[j]];

        // interaction part
        for (int f = 0; f < k; f++) sum_emb[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * k;
            for (int f = 0; f < k; f++) sum_emb[f] += v[f];
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) {
            float s = sum_emb[f];
            float sq = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = V[((long)j * 256 + xi[j]) * k + f];
                sq += v * v;
            }
            inter += 0.5f * (s * s - sq);
        }
        score += inter;

        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    free(sum_emb);
    return 0;
}
```