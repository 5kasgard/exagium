```hypothesis
Family: label-fm (Factorization Machine, degree-2)
Why: Adult has strong pairwise interactions (education×occupation, marital-status×sex, etc.). A binary FM with k=8 latent factors captures these with O(d·k) parameters and ~14·8=112 multiply-adds per item, staying well below label-linear's 719 Ir/item while adding expressive power.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 1500.
```
```python
"""label-fm: Factorization Machine for tabular classification.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Encodes each of the 14 bytes as a categorical field with 256 values (quantile bins or category indices).
Learns a binary FM: score = bias + Σ w_{j,v} + ½ Σ_f ( (Σ v_{j,v,f})² - Σ v_{j,v,f}² )
Trains with Adam on binary cross-entropy; hyperparameters (k, lr, epochs) chosen on last 20% tuning split."""
import json, math, struct, sys

import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)

# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = {
    "k": [4, 8, 16],
    "lr": [0.03, 0.01, 0.003],
    "epochs": [15, 30, 50],
    "batch": 256,
    "l2": 1e-5,
}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, bias, W, V, k):
    """X: (n, d) uint8. Returns scores (n,)"""
    n, d = X.shape
    # linear term
    lin = bias + np.sum(W[np.arange(d), X.T], axis=0)  # (n,)
    # factor term
    V_sum = np.zeros((n, k), dtype=np.float32)
    V_sq_sum = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        Vj = V[j, X[:, j]]  # (n, k)
        V_sum += Vj
        V_sq_sum += Vj * Vj
    factor = 0.5 * np.sum(V_sum * V_sum - V_sq_sum, axis=1)
    return lin + factor


def train_fm(X_tr, y_tr, X_val, y_val, k, lr, epochs, batch, l2):
    n, d = X_tr.shape
    # init
    bias = 0.0
    W = RNG.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = RNG.normal(0, 0.01, (d, 256, k)).astype(np.float32)

    # Adam state
    m_b, v_b = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_params = None

    for epoch in range(epochs):
        order = RNG.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            Xb, yb = X_tr[idx], y_tr[idx]
            bs = len(yb)

            # forward
            lin = bias + np.sum(W[np.arange(d), Xb.T], axis=0)
            V_sum = np.zeros((bs, k), dtype=np.float32)
            V_sq_sum = np.zeros((bs, k), dtype=np.float32)
            for j in range(d):
                Vj = V[j, Xb[:, j]]
                V_sum += Vj
                V_sq_sum += Vj * Vj
            factor = 0.5 * np.sum(V_sum * V_sum - V_sq_sum, axis=1)
            score = lin + factor

            # gradient of binary cross-entropy with logits
            p = 1.0 / (1.0 + np.exp(-score))
            grad_score = (p - yb) / bs  # (bs,)

            # bias grad
            g_b = np.sum(grad_score)

            # linear grad
            g_W = np.zeros_like(W)
            for j in range(d):
                vals = Xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        g_W[j, v] = np.sum(grad_score[mask])

            # factor grad
            g_V = np.zeros_like(V)
            for j in range(d):
                Vj = V[j, Xb[:, j]]  # (bs, k)
                # d_factor/d_Vj = V_sum - Vj
                d_factor = V_sum - Vj  # (bs, k)
                grad_Vj = grad_score[:, None] * d_factor  # (bs, k)
                vals = Xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        g_V[j, v] = np.sum(grad_Vj[mask], axis=0)

            # L2 regularization
            g_W += l2 * W
            g_V += l2 * V

            t += 1
            # Adam updates
            m_b = beta1 * m_b + (1 - beta1) * g_b
            v_b = beta2 * v_b + (1 - beta2) * (g_b * g_b)
            m_W = beta1 * m_W + (1 - beta1) * g_W
            v_W = beta2 * v_W + (1 - beta2) * (g_W * g_W)
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * (g_V * g_V)

            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            m_W_hat = m_W / (1 - beta1 ** t)
            v_W_hat = v_W / (1 - beta2 ** t)
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)

            bias -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)
            W -= lr * m_W_hat / (np.sqrt(v_W_hat) + eps)
            V -= lr * m_V_hat / (np.sqrt(v_V_hat) + eps)

        # validation accuracy
        val_score = fm_forward(X_val, bias, W, V, k)
        val_pred = (val_score > 0).astype(np.int64)
        val_acc = np.mean(val_pred == y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = (bias.copy(), W.copy(), V.copy())

    return best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    # tuning split: last 20% in file order
    n = len(X)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_val = -1.0
    best_cfg = None
    best_weights = None

    for k in GRID["k"]:
        for lr in GRID["lr"]:
            for epochs in GRID["epochs"]:
                # reset RNG for each config to keep determinism across configs
                np.random.seed(SEED)
                global RNG
                RNG = np.random.default_rng(SEED)
                bias, W, V = train_fm(X_tr, y_tr, X_val, y_val, k, lr, epochs, GRID["batch"], GRID["l2"])
                val_score = fm_forward(X_val, bias, W, V, k)
                val_pred = (val_score > 0).astype(np.int64)
                val_acc = np.mean(val_pred == y_val)
                if val_acc > best_val:
                    best_val = val_acc
                    best_cfg = (k, lr, epochs)
                    best_weights = (bias, W, V)

    # retrain on full data with best config
    k, lr, epochs = best_cfg
    np.random.seed(SEED)
    RNG = np.random.default_rng(SEED)
    bias, W, V = train_fm(X, y, X_val[:1], y_val[:1], k, lr, epochs, GRID["batch"], GRID["l2"])  # dummy val

    # save weights
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", bias)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (one per feature). Output record: 1 byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k <= 0 || k > 64) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *Vsum = malloc(k * sizeof(float));
    float *Vsqsum = malloc(k * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != (uint32_t)d) { fprintf(stderr, "item %ld: %u bytes != %d\n", i, len, d); return 3; }

        float score = bias;
        for (int f = 0; f < k; f++) { Vsum[f] = 0.0f; Vsqsum[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += W[(long)j * 256 + v];
            const float *Vj = V + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float val = Vj[f];
                Vsum[f] += val;
                Vsqsum[f] += val * val;
            }
        }
        for (int f = 0; f < k; f++) {
            score += 0.5f * (Vsum[f] * Vsum[f] - Vsqsum[f]);
        }
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```