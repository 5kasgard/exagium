```hypothesis
We propose a Factorization Machine (FM) family that models pairwise feature interactions via low-rank latent vectors per feature value. On tabular data with mixed categorical/numeric features, FMs often outperform linear models by capturing interactions while remaining fast at inference (O(d·k)). We expect it to beat label-linear (0.8524) and approach label-gbdt (0.8664) with lower CPU cost than MLP. If dev accuracy is ≤0.8524 or CPU cost exceeds label-mlp16, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on the tuning split (last 20% of train.in)
SEED = 1
K = 8                 # latent dimension
LR = 0.01             # learning rate
L2 = 1e-4             # L2 regularization
BATCH = 256           # minibatch size
EPOCHS_FULL = 20      # epochs when training on full data
EPOCHS_TUNE = 5       # epochs during hyperparameter tuning
GRID = [              # small grid for tuning split
    {'k': 4, 'lr': 0.01, 'l2': 1e-4},
    {'k': 8, 'lr': 0.01, 'l2': 1e-4},
    {'k': 16, 'lr': 0.005, 'l2': 1e-4},
]

MAGIC = 0x464D4C31    # "FML1" in little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(X, w0, w_lin, V):
    """X: (batch, d) uint8. Returns logits (batch,)."""
    batch = X.shape[0]
    d = X.shape[1]
    # linear term
    lin = w0 + np.sum(w_lin[np.arange(d), X.T], axis=0)
    # interaction term
    V_x = V[np.arange(d), X.T].transpose(1, 0, 2)   # (batch, d, k)
    sum_f = np.sum(V_x, axis=1)                     # (batch, k)
    sum_sq_f = np.sum(V_x**2, axis=1)
    inter = 0.5 * np.sum(sum_f**2 - sum_sq_f, axis=1)
    return lin + inter

def train_fm(X_tr, y_tr, X_val, y_val, k, lr, l2, batch, epochs, rng):
    n, d = X_tr.shape
    # initialize parameters
    w0 = np.float32(0.0)
    w_lin = rng.normal(0, 0.01, size=(d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, size=(d, 256, k)).astype(np.float32)
    # Adam state
    m_w0 = v_w0 = 0.0
    m_w = np.zeros_like(w_lin)
    v_w = np.zeros_like(w_lin)
    m_V = np.zeros_like(V)
    v_V = np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb = X_tr[idx]
            yb = y_tr[idx]
            bsz = len(idx)

            # forward
            V_x = V[np.arange(d), xb.T].transpose(1, 0, 2)   # (bsz, d, k)
            sum_f = np.sum(V_x, axis=1)
            sum_sq_f = np.sum(V_x**2, axis=1)
            lin = w0 + np.sum(w_lin[np.arange(d), xb.T], axis=0)
            inter = 0.5 * np.sum(sum_f**2 - sum_sq_f, axis=1)
            logit = lin + inter
            p = sigmoid(logit)
            grad_logit = p - yb   # (bsz,)

            # gradients
            gw0 = np.mean(grad_logit)
            gw = np.zeros_like(w_lin)
            for j in range(d):
                np.add.at(gw[j], xb[:, j], grad_logit)
            gw /= bsz

            gV = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                for f in range(k):
                    term = grad_logit * (sum_f[:, f] - V[j, vals, f])
                    np.add.at(gV[j, :, f], vals, term)
            gV /= bsz

            # L2
            gw0 += l2 * w0
            gw += l2 * w_lin
            gV += l2 * V

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= lr * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)
            # w_lin
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w_lin -= lr * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= lr * (m_V / (1 - beta1**t)) / (np.sqrt(v_V / (1 - beta2**t)) + eps)

    # validation accuracy
    logits_val = fm_forward(X_val, w0, w_lin, V)
    preds_val = (logits_val > 0).astype(np.int64)
    acc = np.mean(preds_val == y_val)
    return w0, w_lin, V, acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    n = len(X)
    val_size = n // 5
    idx = np.arange(n)
    tr_idx, val_idx = idx[:-val_size], idx[-val_size:]
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # hyperparameter tuning on the tuning split
    best_acc = -1.0
    best_cfg = None
    for cfg in GRID:
        w0, w_lin, V, acc = train_fm(X_tr, y_tr, X_val, y_val,
                                     cfg['k'], cfg['lr'], cfg['l2'],
                                     BATCH, EPOCHS_TUNE, rng)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = (w0, w_lin, V)

    # retrain on full data with best config
    w0, w_lin, V, _ = train_fm(X, y, X_val, y_val,  # validation set unused but kept for signature
                               best_cfg['k'], best_cfg['lr'], best_cfg['l2'],
                               BATCH, EPOCHS_FULL, rng)

    # write weights.bin
    k = best_cfg['k']
    # header: magic, d, k, C
    out = struct.pack("<4i", MAGIC, d, k, C)
    # per feature: linear[256], V[256*k]
    for j in range(d):
        out += w_lin[j].astype("<f4").tobytes()
        out += V[j].astype("<f4").tobytes()
    # bias
    out += np.array([w0], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (0 or 1). */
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
    if (C != 2 || k < 1 || k > 64 || d < 1) { fprintf(stderr, "bad header\n"); return 3; }
    /* expected size: 16 + d*256*(1+k)*4 + 4 */
    long expected = 16L + (long)d * 256L * (1L + k) * 4L + 4L;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *w_lin = (const float *)(hd + 4);                 // [d][256]
    const float *V = w_lin + (long)d * 256;                       // [d][256][k]
    const float *w0 = V + (long)d * 256 * k;                      // [1]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_f = calloc(k, sizeof(float));
    float *sum_sq_f = calloc(k, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float linear = w0[0];
        memset(sum_f, 0, k * sizeof(float));
        memset(sum_sq_f, 0, k * sizeof(float));

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear += w_lin[(long)j * 256 + v];
            const float *Vjv = V + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float val = Vjv[f];
                sum_f[f] += val;
                sum_sq_f[f] += val * val;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < k; f++)
            inter += 0.5f * (sum_f[f] * sum_f[f] - sum_sq_f[f]);

        float score = linear + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_f); free(sum_sq_f);
    return 0;
}
```