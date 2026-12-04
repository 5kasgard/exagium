```hypothesis
Family: label-fm (Factorization Machine on raw byte features). Each of the 14 input bytes indexes into per-feature embedding tables (linear + k-dim interaction). Captures pairwise feature interactions with O(d*k) inference cost. Expect to beat label-linear (0.8524) because Adult has strong feature interactions (e.g., education × occupation). Failure: if dev accuracy ≤ 0.8524 or inference cost exceeds label-linear by >2×.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Trains on first 80% of train.in (file order), validates on last 20% to choose hyperparameters,
then retrains on all data. Exports: magic, d, k, C, w0, w[d][256], v[d][256][k] (float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
EPOCHS = 30
L2 = 1e-4
GRID_K = [4, 8, 16]
GRID_LR = [0.01, 0.03]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, w0, w, v, k):
    """X: (B, d) int32. Returns logits (B,)."""
    B, d = X.shape
    # linear
    w_batch = w[np.arange(d), X.T].T  # (B, d)
    linear = w0 + w_batch.sum(axis=1)
    # interaction
    v_batch = v[np.arange(d), X.T].transpose(1, 0, 2)  # (B, d, k)
    sum_v = v_batch.sum(axis=1)               # (B, k)
    sum_v_sq = (v_batch ** 2).sum(axis=1)     # (B, k)
    interaction = 0.5 * ((sum_v ** 2 - sum_v_sq).sum(axis=1))
    return linear + interaction


def fm_backward(X, y, logits, w, v, k, l2):
    """Returns gradients (dw0, dw, dv)."""
    B, d = X.shape
    p = 1.0 / (1.0 + np.exp(-logits))
    dlogit = (p - y) / B                      # (B,)

    dw0 = dlogit.sum()

    dw = np.zeros_like(w)
    dv = np.zeros_like(v)

    # v_batch for gradient computation
    v_batch = v[np.arange(d), X.T].transpose(1, 0, 2)  # (B, d, k)
    sum_v = v_batch.sum(axis=1)               # (B, k)

    for j in range(d):
        idx = X[:, j]
        # linear gradient
        np.add.at(dw[j], idx, dlogit)
        # interaction gradient
        sum_v_minus_v = sum_v - v_batch[:, j, :]   # (B, k)
        for f in range(k):
            np.add.at(dv[j, :, f], idx, dlogit * sum_v_minus_v[:, f])

    # L2
    dw += l2 * w
    dv += l2 * v
    return dw0, dw, dv


def adam_update(params, grads, states, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    """params, grads, states are lists of arrays."""
    for p, g, (m, v) in zip(params, grads, states):
        m *= beta1; m += (1 - beta1) * g
        v *= beta2; v += (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)


def train_fm(X_train, y_train, X_val, y_val, k, lr, epochs, batch, l2, rng):
    n, d = X_train.shape
    # init
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = (rng.normal(0, 0.01, (d, 256, k))).astype(np.float32)

    # Adam states
    state_w0 = (np.float32(0.0), np.float32(0.0))
    state_w = (np.zeros_like(w), np.zeros_like(w))
    state_v = (np.zeros_like(v), np.zeros_like(v))
    params = [w0, w, v]
    states = [state_w0, state_w, state_v]

    best_val_acc = -1.0
    best_params = None
    t = 0

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            Xb = X_train[idx]
            yb = y_train[idx]

            logits = fm_forward(Xb, w0, w, v, k)
            dw0, dw, dv = fm_backward(Xb, yb, logits, w, v, k, l2)

            t += 1
            grads = [dw0, dw, dv]
            adam_update(params, grads, states, t, lr)

        # validation accuracy
        val_logits = fm_forward(X_val, w0, w, v, k)
        val_pred = (val_logits > 0).astype(np.int64)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = (w0.copy(), w.copy(), v.copy())

    return best_params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # split: last 20% for validation (tuning)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    best_cfg = None
    best_val = -1.0
    best_params = None

    for k in GRID_K:
        for lr in GRID_LR:
            # reset rng for each config to keep deterministic
            cfg_rng = np.random.default_rng(SEED)
            params, val_acc = train_fm(X_train, y_train, X_val, y_val, k, lr, EPOCHS, BATCH, L2, cfg_rng)
            if val_acc > best_val:
                best_val = val_acc
                best_cfg = (k, lr)
                best_params = params

    # retrain on full data with best config
    k, lr = best_cfg
    full_rng = np.random.default_rng(SEED)
    final_params, _ = train_fm(X, y, X, y, k, lr, EPOCHS, BATCH, L2, full_rng)
    w0, w, v = final_params

    # save weights
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, k, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k <= 0 || k > 32) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (1L + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float linear = w0;
        float sum_v[32] = {0};
        float sum_v_sq[32] = {0};

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            long base_w = (long)j * 256 + val;
            linear += w[base_w];
            long base_v = (long)j * 256 * k + (long)val * k;
            for (int f = 0; f < k; f++) {
                float vf = v[base_v + f];
                sum_v[f] += vf;
                sum_v_sq[f] += vf * vf;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < k; f++) {
            interaction += sum_v[f] * sum_v[f] - sum_v_sq[f];
        }
        interaction *= 0.5f;

        float logit = linear + interaction;
        out_byte = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```