```hypothesis
Factorization machine on raw byte features (one embedding vector per feature-value pair) captures pairwise interactions with O(d^2*k) inference cost. For d=14, k=4 this is ~800 multiply-adds per item, comparable to label-linear but with interaction terms. Expect dev accuracy > 0.8524. If accuracy ≤ label-linear or Ir/item > 2000, the family does not improve the trade-off.
```
```python
"""Factorization Machine on raw byte features (categorical + ordinal quantile bins).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weight format: magic 0x464D4C31, d, k, C; float32 w0, w[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
K = 4           # embedding dimension
SEED = 1
LR = 0.03
L2 = 1e-4
BATCH = 256
MAX_EPOCHS = 50
SAMPLES = 600000  # same budget as label-linear


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2

    # Split off tuning set (last 20% in file order)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    # Parameters: w0 (1), w[d][256], V[d][256][K]
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = rng.uniform(-0.01, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val = -1.0
    best_params = None
    patience = 5
    wait = 0

    def compute_loss(Xb, yb):
        # Xb: (B, d) uint8, yb: (B,) int64
        B = Xb.shape[0]
        # Linear part
        lin = w0 + np.sum(w[np.arange(d), Xb.T].T, axis=1)  # (B,)
        # Interaction part: sum_{i<j} <V_i, V_j>
        inter = np.zeros(B, dtype=np.float32)
        for i in range(d):
            Vi = V[i, Xb[:, i]]  # (B, K)
            for j in range(i + 1, d):
                Vj = V[j, Xb[:, j]]
                inter += np.sum(Vi * Vj, axis=1)
        logit = lin + inter
        p = sigmoid(logit)
        # Binary cross-entropy
        loss = -np.mean(yb * np.log(p + 1e-12) + (1 - yb) * np.log(1 - p + 1e-12))
        return loss, logit, p

    def compute_grad(Xb, yb, logit, p):
        B = Xb.shape[0]
        grad = (p - yb).astype(np.float32) / B  # (B,)
        # w0
        gw0 = np.sum(grad)
        # w
        gw = np.zeros_like(w)
        for i in range(d):
            np.add.at(gw[i], Xb[:, i], grad)
        # V
        gV = np.zeros_like(V)
        for i in range(d):
            Vi = V[i, Xb[:, i]]  # (B, K)
            for j in range(i + 1, d):
                Vj = V[j, Xb[:, j]]
                # d(inter)/dVi = Vj * grad[:,None]
                gVi = Vj * grad[:, None]
                gVj = Vi * grad[:, None]
                np.add.at(gV[i], Xb[:, i], gVi)
                np.add.at(gV[j], Xb[:, j], gVj)
        # L2 regularization
        gw0 += L2 * w0
        gw += L2 * w
        gV += L2 * V
        return gw0, gw, gV

    n_tr = X_tr.shape[0]
    steps_per_epoch = math.ceil(n_tr / BATCH)
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))

    for step in range(max_steps):
        # Mini-batch
        idx = rng.integers(0, n_tr, BATCH)
        Xb, yb = X_tr[idx], y_tr[idx]
        loss, logit, p = compute_loss(Xb, yb)
        gw0, gw, gV = compute_grad(Xb, yb, logit, p)

        t += 1
        # Adam update
        m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
        v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
        m_w = beta1 * m_w + (1 - beta1) * gw
        v_w = beta2 * v_w + (1 - beta2) * gw * gw
        m_V = beta1 * m_V + (1 - beta1) * gV
        v_V = beta2 * v_V + (1 - beta2) * gV * gV

        m_w0_hat = m_w0 / (1 - beta1 ** t)
        v_w0_hat = v_w0 / (1 - beta2 ** t)
        m_w_hat = m_w / (1 - beta1 ** t)
        v_w_hat = v_w / (1 - beta2 ** t)
        m_V_hat = m_V / (1 - beta1 ** t)
        v_V_hat = v_V / (1 - beta2 ** t)

        w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
        w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)
        V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

        # Validation every epoch
        if (step + 1) % steps_per_epoch == 0:
            val_loss, _, _ = compute_loss(X_val, y_val)
            val_acc = np.mean((sigmoid(compute_loss(X_val, y_val)[1]) > 0.5) == y_val)
            if val_acc > best_val:
                best_val = val_acc
                best_params = (w0.copy(), w.copy(), V.copy())
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

    if best_params is not None:
        w0, w, V = best_params

    # Write weights
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class (0 or 1).
 * Weight format: magic 0x464D4C31, d, k, C; float32 w0, w[d][256], V[d][256][k]. */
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
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || K < 1 || K > 16) { fprintf(stderr, "bad header\n"); return 3; }

    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (size_t)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *vi = malloc((size_t)d * K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = w0;
        // Load embeddings for this record
        for (int j = 0; j < d; j++) {
            int idx = xi[j];
            logit += w[(size_t)j * 256 + idx];
            const float *v = V + ((size_t)j * 256 + idx) * K;
            memcpy(vi + (size_t)j * K, v, K * sizeof(float));
        }
        // Pairwise interactions
        for (int i = 0; i < d; i++) {
            float *vi_ptr = vi + (size_t)i * K;
            for (int j = i + 1; j < d; j++) {
                float *vj_ptr = vi + (size_t)j * K;
                for (int f = 0; f < K; f++) logit += vi_ptr[f] * vj_ptr[f];
            }
        }
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = prob > 0.5f ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```