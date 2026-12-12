```hypothesis
Family: Factorization Machine (FM) with low-rank embeddings for pairwise feature interactions.
Why: Adult data mixes ordinal and categorical features where pairwise interactions (e.g., education×occupation) are predictive. FM models all pairwise interactions via dot products of small embeddings (rank k), adding only O(d·k) parameters and O(d²·k) inference ops. It often beats linear models on tabular data while staying fast.
Failure signal: Dev accuracy ≤ 0.8524 (label-linear) or inference cost > 719 Ir/item.
```

```python
"""Factorization Machine for tabular binary classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Hyperparameters chosen on last 20% of train.in (file order), then retrain on all.
Format: magic 0x464D0001, int32 d, k, C; float32 w0; float32 w[d][256]; float32 v[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
GRID = {
    'k': [2, 4, 8],
    'lr': [0.01, 0.03],
    'l2': [1e-4, 1e-3],
    'epochs': [10, 20, 30],
    'batch': 64,
}
VAL_FRACTION = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_init(d, k, rng):
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = rng.normal(0, 0.01, size=(d, 256, k)).astype(np.float32)
    return w0, w, v


def fm_forward(w0, w, v, X, k):
    """X: (n, d) uint8. Returns scores (n,)."""
    n, d = X.shape
    scores = np.full(n, w0, dtype=np.float32)
    # linear part
    for i in range(d):
        scores += w[i, X[:, i]]
    # pairwise interactions
    for i in range(d):
        vi = v[i, X[:, i]]          # (n, k)
        for j in range(i + 1, d):
            vj = v[j, X[:, j]]
            scores += np.sum(vi * vj, axis=1)
    return scores


def fm_train(X, y, k, lr, l2, epochs, batch, rng):
    """y in {0,1}. Convert to {-1,1} for logistic loss."""
    n, d = X.shape
    y_pm = (y * 2 - 1).astype(np.float32)   # -1 / +1
    w0, w, v = fm_init(d, k, rng)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_v = np.zeros_like(v)
    v_v = np.zeros_like(v)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xi = X[idx]
            yi = y_pm[idx]
            b = len(idx)
            # forward
            scores = fm_forward(w0, w, v, xi, k)
            # logistic loss gradient: -y * sigmoid(-y * score)
            z = -yi * scores
            sig = 1.0 / (1.0 + np.exp(-z))          # sigmoid(-y*score)
            grad_loss = -yi * sig                    # dL/dscore
            # gradients
            gw0 = grad_loss.mean() + l2 * w0
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)
            # linear gradients
            for i in range(d):
                vals = xi[:, i]
                for val in range(256):
                    mask = (vals == val)
                    if np.any(mask):
                        gw[i, val] = grad_loss[mask].mean() + l2 * w[i, val]
            # interaction gradients
            for i in range(d):
                vi = v[i, xi[:, i]]          # (b, k)
                for j in range(i + 1, d):
                    vj = v[j, xi[:, j]]
                    # dscore/dvi = vj, dscore/dvj = vi
                    # grad for vi: grad_loss * vj
                    gvi = grad_loss[:, None] * vj
                    gvj = grad_loss[:, None] * vi
                    # accumulate per value
                    for val in range(256):
                        mask = (xi[:, i] == val)
                        if np.any(mask):
                            gv[i, val] += gvi[mask].mean(axis=0) + l2 * v[i, val]
                    for val in range(256):
                        mask = (xi[:, j] == val)
                        if np.any(mask):
                            gv[j, val] += gvj[mask].mean(axis=0) + l2 * v[j, val]
            # Adam updates
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= lr * m_hat / (np.sqrt(v_hat) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            m_hat = m_w / (1 - beta1 ** t)
            v_hat = v_w / (1 - beta2 ** t)
            w -= lr * m_hat / (np.sqrt(v_hat) + eps)
            # v
            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * gv * gv
            m_hat = m_v / (1 - beta1 ** t)
            v_hat = v_v / (1 - beta2 ** t)
            v -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return w0, w, v


def fm_accuracy(w0, w, v, X, y, k):
    scores = fm_forward(w0, w, v, X, k)
    pred = (scores > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = int(n * VAL_FRACTION)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_model = None

    # grid search
    for k in GRID['k']:
        for lr in GRID['lr']:
            for l2 in GRID['l2']:
                for epochs in GRID['epochs']:
                    # deterministic per trial
                    trial_rng = np.random.default_rng(SEED + hash((k, lr, l2, epochs)) % 2**32)
                    w0, w, v = fm_train(X_train, y_train, k, lr, l2, epochs, GRID['batch'], trial_rng)
                    acc = fm_accuracy(w0, w, v, X_val, y_val, k)
                    if acc > best_acc:
                        best_acc = acc
                        best_params = (k, lr, l2, epochs)
                        best_model = (w0, w, v)
                    print(f"k={k} lr={lr} l2={l2} ep={epochs} val_acc={acc:.4f}", file=sys.stderr)

    print(f"Best: k={best_params[0]} lr={best_params[1]} l2={best_params[2]} ep={best_params[3]} val_acc={best_acc:.4f}", file=sys.stderr)

    # retrain on full data with best params
    k, lr, l2, epochs = best_params
    full_rng = np.random.default_rng(SEED + 12345)
    w0, w, v = fm_train(X, y, k, lr, l2, epochs, GRID['batch'], full_rng)

    # save weights.bin
    magic = 0x464D0001
    header = struct.pack("<4i", magic, d, k, C)
    # w0, w (d*256), v (d*256*k)
    payload = struct.pack("<f", w0)
    payload += w.astype("<f4").tobytes()
    payload += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + payload)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary classification.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class (0 or 1). */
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
    if (C != 2 || d <= 0 || k <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;                     // [d][256]
    const float *v = w + (long)d * 256;         // [d][256][k]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float score = w0;
        // linear part
        for (int j = 0; j < d; j++) {
            score += w[j * 256 + xi[j]];
        }
        // pairwise interactions
        for (int i1 = 0; i1 < d; i1++) {
            const float *vi = v + ((long)i1 * 256 + xi[i1]) * k;
            for (int i2 = i1 + 1; i2 < d; i2++) {
                const float *vj = v + ((long)i2 * 256 + xi[i2]) * k;
                float dot = 0.0f;
                for (int f = 0; f < k; f++) dot += vi[f] * vj[f];
                score += dot;
            }
        }
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```