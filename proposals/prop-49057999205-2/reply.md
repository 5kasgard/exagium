```hypothesis
Family: label-fm (Factorization Machines for tabular data). 
Why: Adult has strong pairwise interactions (e.g., education×occupation, capital-gain×hours) that linear models miss. FM captures all pairwise interactions with O(d·k) parameters and inference cost, where k is the factor size. It should beat label-linear (0.8524) while staying faster than label-mlp16 (2325 Ir/item). 
Failure signal: dev accuracy ≤ 0.8524 or Ir/item ≥ 2500 without accuracy gain.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x464D31, d, k, C, w0[C], w[d][256][C], v[d][256][k] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-5
BATCH = 256
MAX_EPOCHS = 50
K_CANDIDATES = [4, 8, 16, 32]  # factor sizes to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, w0, w, v):
    """X: (n, d) uint8. Returns scores (n, C)."""
    n, d = X.shape
    C = w0.shape[0]
    k = v.shape[2]
    # linear part
    scores = np.tile(w0, (n, 1))  # (n, C)
    for j in range(d):
        scores += w[j, X[:, j], :]  # (n, C)
    # interaction part
    s = np.zeros((n, k), dtype=np.float32)
    sq = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        vj = v[j, X[:, j], :]  # (n, k)
        s += vj
        sq += vj * vj
    interaction = 0.5 * np.sum(s * s - sq, axis=1)  # (n,)
    scores += interaction[:, None]
    return scores


def fm_gradients(X, y, w0, w, v, scores):
    """Compute gradients for a batch. Returns (gw0, gw, gv)."""
    n, d = X.shape
    C = w0.shape[0]
    k = v.shape[2]
    # softmax gradient
    probs = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n  # (n, C)

    gw0 = probs.sum(axis=0)  # (C,)
    gw = np.zeros_like(w)   # (d, 256, C)
    gv = np.zeros_like(v)   # (d, 256, k)

    # gradient for linear weights
    for j in range(d):
        idx = X[:, j]
        for c in range(C):
            np.add.at(gw[j, :, c], idx, probs[:, c])

    # gradient for interaction
    # dL/dinteraction_i = sum_c probs[i, c]
    dL_dinter = probs.sum(axis=1)  # (n,)
    # s = sum_j v_j, sq = sum_j v_j^2
    s = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        s += v[j, X[:, j], :]
    for j in range(d):
        vj = v[j, X[:, j], :]  # (n, k)
        # d interaction / d vj = (s - vj) * dL_dinter[:, None]
        grad_vj = (s - vj) * dL_dinter[:, None]  # (n, k)
        for l in range(k):
            np.add.at(gv[j, :, l], X[:, j], grad_vj[:, l])

    return gw0, gw, gv


def train_fm(X, y, C, k, rng, epochs, batch, lr, l2):
    n, d = X.shape
    # initialize
    w0 = rng.normal(0, 0.01, C).astype(np.float32)
    w = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    v = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            Xb, yb = X[idx], y[idx]
            scores = fm_forward(Xb, w0, w, v)
            gw0, gw, gv = fm_gradients(Xb, yb, w0, w, v, scores)
            # L2 regularization
            gw0 += l2 * w0
            gw += l2 * w
            gv += l2 * v
            t += 1
            # Adam update
            for param, grad, m, vv in [
                (w0, gw0, m_w0, v_w0),
                (w, gw, m_w, v_w),
                (v, gv, m_v, v_v),
            ]:
                m *= beta1; m += (1 - beta1) * grad
                vv *= beta2; vv += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = vv / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return w0, w, v


def evaluate(X, y, w0, w, v):
    scores = fm_forward(X, w0, w, v)
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # tuning split: last 20%
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_k, best_acc = None, -1.0
    for k in K_CANDIDATES:
        # train on tuning train split
        w0, w, v = train_fm(X_tr, y_tr, C, k, rng, MAX_EPOCHS, BATCH, LR, L2)
        acc = evaluate(X_val, y_val, w0, w, v)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # retrain on all data with best_k
    rng = np.random.default_rng(SEED)  # reset for reproducibility
    w0, w, v = train_fm(X, y, C, best_k, rng, MAX_EPOCHS, BATCH, LR, L2)

    # pack weights: magic, d, k, C, then floats
    magic = 0x464D31  # "FM1"
    out = struct.pack("<4i", magic, d, best_k, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: one byte class index. */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || k < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L
        + 4L * C
        + 4L * d * 256 * C
        + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *w = p; p += (long)d * 256 * C;
    const float *v = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * k);
    float *sq = malloc(sizeof(float) * k);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = w0[c];
        memset(s, 0, sizeof(float) * k);
        memset(sq, 0, sizeof(float) * k);

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            const float *wj = w + ((long)j * 256 + val) * C;
            for (int c = 0; c < C; c++) scores[c] += wj[c];
            const float *vj = v + ((long)j * 256 + val) * k;
            for (int l = 0; l < k; l++) {
                float vjl = vj[l];
                s[l] += vjl;
                sq[l] += vjl * vjl;
            }
        }

        float inter = 0.0f;
        for (int l = 0; l < k; l++) inter += s[l] * s[l] - sq[l];
        inter *= 0.5f;
        for (int c = 0; c < C; c++) scores[c] += inter;

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```