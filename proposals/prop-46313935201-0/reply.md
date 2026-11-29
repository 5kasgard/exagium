```hypothesis
Family: label-fm (Factorization Machine).
Why: Adult has strong pairwise interactions (e.g., education×occupation, marital×sex) that linear models miss. FM captures all pairwise interactions via low-rank embeddings (k=8) with O(d*k) inference using the sum‑square trick, adding only ~100 FLOPs/item over linear. It should beat label‑linear (0.852) and approach label‑mlp16 (0.859) at lower cost.
Failure: If dev accuracy ≤ 0.853 or instructions/item > 1500, the model doesn't justify its complexity.
```

```python
"""Factorization Machine for tabular label tasks with fixed‑size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Tunes embedding rank k on last 20% of train.in, then retrains on all data.
Exports: magic 0x464D0001, d, k, C, 256; float32 b, w[d,256], V[d,256,k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS_TUNE, EPOCHS_FULL = 0.01, 1e-4, 256, 5, 30
K_CHOICES = [4, 8, 16]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_model(d, k, rng):
    b = np.float32(0.0)
    w = np.zeros((d, 256), np.float32)
    V = (rng.uniform(-1, 1, (d, 256, k)) * math.sqrt(6.0 / k)).astype(np.float32)
    return b, w, V


def forward(X, b, w, V):
    n, d = X.shape
    k = V.shape[2]
    # linear
    lin = b + np.sum(w[np.arange(d), X.T], axis=0)  # (n,)
    # interaction via sum‑square trick
    emb = V[np.arange(d)[:, None], X.T, :]          # (d, n, k)
    emb = emb.transpose(1, 0, 2)                    # (n, d, k)
    sum_emb = emb.sum(axis=1)                       # (n, k)
    sum_sq = (emb * emb).sum(axis=1)                # (n, k)
    inter = 0.5 * ((sum_emb * sum_emb).sum(axis=1) - sum_sq.sum(axis=1))
    return lin + inter


def predict(X, b, w, V):
    score = forward(X, b, w, V)
    return (score > 0).astype(np.int64)


def accuracy(X, y, b, w, V):
    return np.mean(predict(X, b, w, V) == y)


def train_epoch(X, y, b, w, V, lr, l2, batch, rng, state):
    n, d = X.shape
    k = V.shape[2]
    order = rng.permutation(n)
    t = state["t"]
    for s in range(0, n, batch):
        idx = order[s:s + batch]
        xb, yb = X[idx], y[idx]
        m = len(yb)
        # forward
        score = forward(xb, b, w, V)
        p = 1.0 / (1.0 + np.exp(-score))
        dL = p - yb                          # (m,)
        # gradients
        db = dL.mean()
        # linear weights
        dw = np.zeros_like(w)
        for j in range(d):
            np.add.at(dw[j], xb[:, j], dL)
        dw /= m
        # embeddings
        emb = V[np.arange(d)[:, None], xb.T, :].transpose(1, 0, 2)  # (m, d, k)
        sum_emb = emb.sum(axis=1)                                     # (m, k)
        dV = np.zeros_like(V)
        for j in range(d):
            grad_emb = dL[:, None] * (sum_emb - emb[:, j, :])         # (m, k)
            np.add.at(dV[j], xb[:, j], grad_emb)
        dV /= m
        # L2
        dw += l2 * w
        dV += l2 * V
        # Adam updates
        t += 1
        for param, grad, (m_, v_) in zip(
            [b, w, V], [db, dw, dV], state["adam"]
        ):
            m_ *= 0.9; m_ += 0.1 * grad
            v_ *= 0.999; v_ += 0.001 * grad * grad
            m_hat = m_ / (1 - 0.9 ** t)
            v_hat = v_ / (1 - 0.999 ** t)
            param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    state["t"] = t


def train_fm(X, y, k, epochs, batch, lr, l2, seed):
    d = X.shape[1]
    rng = np.random.default_rng(seed)
    b, w, V = init_model(d, k, rng)
    state = {
        "t": 0,
        "adam": [
            (np.zeros_like(b), np.zeros_like(b)),
            (np.zeros_like(w), np.zeros_like(w)),
            (np.zeros_like(V), np.zeros_like(V)),
        ],
    }
    for _ in range(epochs):
        train_epoch(X, y, b, w, V, lr, l2, batch, rng, state)
    return b, w, V


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    n_val = n // 5
    tr_X, val_X = X[:n - n_val], X[n - n_val:]
    tr_y, val_y = y[:n - n_val], y[n - n_val:]

    best_k, best_acc = K_CHOICES[0], -1.0
    for k in K_CHOICES:
        b, w, V = train_fm(tr_X, tr_y, k, EPOCHS_TUNE, BATCH, LR, L2, SEED)
        acc = accuracy(val_X, val_y, b, w, V)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # retrain on full data
    b, w, V = train_fm(X, y, best_k, EPOCHS_FULL, BATCH, LR, L2, SEED)

    d, C = X.shape[1], card["classes"]
    out = struct.pack("<5i", 0x464D0001, d, best_k, C, 256)
    out += np.array([b], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3], nvals = hd[4];
    if (d != 14 || nvals != 256 || C != 2 || k < 1 || k > 16) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 20 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *b = (const float *)(hd + 5);
    const float *w = b + 1;
    const float *V = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_emb[16], sum_sq[16];
    unsigned char pred;

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float score = b[0];
        for (int j = 0; j < d; j++) score += w[(long)j * 256 + xi[j]];

        for (int f = 0; f < k; f++) { sum_emb[f] = 0.0f; sum_sq[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *e = V + ((long)j * 256 + xi[j]) * k;
            for (int f = 0; f < k; f++) {
                sum_emb[f] += e[f];
                sum_sq[f]  += e[f] * e[f];
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) inter += sum_emb[f] * sum_emb[f] - sum_sq[f];
        score += 0.5f * inter;

        pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```