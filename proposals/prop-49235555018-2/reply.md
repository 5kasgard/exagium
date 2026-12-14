```hypothesis
Factorization Machine (FM) for tabular data: learns a linear term per feature value plus pairwise interactions via low-rank latent vectors. Adult has many categorical features where interactions (e.g., education × occupation) are predictive. FMs are fast at inference (O(d·k)) and small (d·256·k params). If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear significantly, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Chooses rank, lr, L2 on tuning split (last 20% of train.in), then trains on all train.
Exports: int32 magic 0x464D464D, d, k, C; float32 bias, W_lin[d*256], V[d*256*k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000  # same as label-linear


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    n_tr = X_tr.shape[0]

    # Hyperparameter grid
    ranks = [4, 8, 16]
    lrs = [0.001, 0.01, 0.1]
    l2s = [0.0, 1e-4, 1e-3]
    best_acc = -1.0
    best_params = None

    rng = np.random.default_rng(SEED)

    for k in ranks:
        for lr in lrs:
            for l2 in l2s:
                # Initialize parameters
                W_lin = np.zeros((d, 256), dtype=np.float32)
                V = (rng.normal(0, 0.01, (d, 256, k)) * np.sqrt(2.0 / k)).astype(np.float32)
                bias = np.float32(0.0)

                # Adam state
                m_W, v_W = np.zeros_like(W_lin), np.zeros_like(W_lin)
                m_V, v_V = np.zeros_like(V), np.zeros_like(V)
                m_b, v_b = np.float32(0.0), np.float32(0.0)
                t = 0

                epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
                for _ in range(epochs):
                    order = rng.permutation(n_tr)
                    for s in range(0, n_tr, BATCH):
                        idx = order[s:s + BATCH]
                        xb, yb = X_tr[idx], y_tr[idx]
                        bsz = len(yb)

                        # Forward
                        lin = bias + np.sum(W_lin[np.arange(d)[:, None], xb.T], axis=0)  # (bsz,)
                        latent = V[np.arange(d)[:, None], xb.T]  # (d, bsz, k)
                        sum_v = latent.sum(axis=0)  # (bsz, k)
                        sum_v2 = (latent ** 2).sum(axis=0)  # (bsz, k)
                        inter = 0.5 * ((sum_v ** 2).sum(axis=1) - sum_v2.sum(axis=1))
                        logit = lin + inter
                        p = 1.0 / (1.0 + np.exp(-logit))
                        g = p - yb  # (bsz,)

                        # Gradients
                        db = g.mean()
                        # Linear weights gradient
                        dW = np.zeros_like(W_lin)
                        for j in range(d):
                            vals = xb[:, j]
                            for v in range(256):
                                mask = (vals == v)
                                if np.any(mask):
                                    dW[j, v] = g[mask].mean()
                        # Latent vectors gradient
                        dV = np.zeros_like(V)
                        for j in range(d):
                            vals = xb[:, j]
                            for v in range(256):
                                mask = (vals == v)
                                if np.any(mask):
                                    # g_i * (sum_v_i - v_ij)
                                    diff = sum_v[mask] - latent[j, mask]  # (m, k)
                                    dV[j, v] = (g[mask, None] * diff).mean(axis=0)
                        # L2 regularization on V only
                        dV += l2 * V

                        # Adam update
                        t += 1
                        beta1, beta2 = 0.9, 0.999
                        eps = 1e-8
                        # bias
                        m_b = beta1 * m_b + (1 - beta1) * db
                        v_b = beta2 * v_b + (1 - beta2) * (db * db)
                        m_b_hat = m_b / (1 - beta1 ** t)
                        v_b_hat = v_b / (1 - beta2 ** t)
                        bias -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)
                        # W_lin
                        m_W = beta1 * m_W + (1 - beta1) * dW
                        v_W = beta2 * v_W + (1 - beta2) * (dW * dW)
                        m_W_hat = m_W / (1 - beta1 ** t)
                        v_W_hat = v_W / (1 - beta2 ** t)
                        W_lin -= lr * m_W_hat / (np.sqrt(v_W_hat) + eps)
                        # V
                        m_V = beta1 * m_V + (1 - beta1) * dV
                        v_V = beta2 * v_V + (1 - beta2) * (dV * dV)
                        m_V_hat = m_V / (1 - beta1 ** t)
                        v_V_hat = v_V / (1 - beta2 ** t)
                        V -= lr * m_V_hat / (np.sqrt(v_V_hat) + eps)

                # Evaluate on validation
                lin = bias + np.sum(W_lin[np.arange(d)[:, None], X_val.T], axis=0)
                latent = V[np.arange(d)[:, None], X_val.T]
                sum_v = latent.sum(axis=0)
                sum_v2 = (latent ** 2).sum(axis=0)
                inter = 0.5 * ((sum_v ** 2).sum(axis=1) - sum_v2.sum(axis=1))
                logit = lin + inter
                pred = (logit > 0).astype(np.int64)
                acc = (pred == y_val).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2, bias.copy(), W_lin.copy(), V.copy())

    # Retrain on full train with best params
    k, lr, l2, bias, W_lin, V = best_params
    rng = np.random.default_rng(SEED)  # reset for reproducibility

    m_W, v_W = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            lin = bias + np.sum(W_lin[np.arange(d)[:, None], xb.T], axis=0)
            latent = V[np.arange(d)[:, None], xb.T]
            sum_v = latent.sum(axis=0)
            sum_v2 = (latent ** 2).sum(axis=0)
            inter = 0.5 * ((sum_v ** 2).sum(axis=1) - sum_v2.sum(axis=1))
            logit = lin + inter
            p = 1.0 / (1.0 + np.exp(-logit))
            g = p - yb

            db = g.mean()
            dW = np.zeros_like(W_lin)
            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        dW[j, v] = g[mask].mean()
            dV = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        diff = sum_v[mask] - latent[j, mask]
                        dV[j, v] = (g[mask, None] * diff).mean(axis=0)
            dV += l2 * V

            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            m_b = beta1 * m_b + (1 - beta1) * db
            v_b = beta2 * v_b + (1 - beta2) * (db * db)
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            bias -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)
            m_W = beta1 * m_W + (1 - beta1) * dW
            v_W = beta2 * v_W + (1 - beta2) * (dW * dW)
            m_W_hat = m_W / (1 - beta1 ** t)
            v_W_hat = v_W / (1 - beta2 ** t)
            W_lin -= lr * m_W_hat / (np.sqrt(v_W_hat) + eps)
            m_V = beta1 * m_V + (1 - beta1) * dV
            v_V = beta2 * v_V + (1 - beta2) * (dV * dV)
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= lr * m_V_hat / (np.sqrt(v_V_hat) + eps)

    # Write weights
    magic = 0x464D464D  # 'FMFM'
    out = struct.pack("<4i", magic, d, k, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class (0 or 1).
 * Weights format: int32 magic(0x464D464D), d, k, C; float32 bias, W_lin[d*256], V[d*256*k]. */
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
    if (nw < 16 || hd[0] != 0x464D464D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0 || d > 256 || k > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *W_lin = p + 1;
    const float *V = W_lin + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * k);
    float *sum_v2 = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float lin = bias;
        for (int u = 0; u < k; u++) { sum_v[u] = 0.0f; sum_v2[u] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += W_lin[(long)j * 256 + v];
            const float *vec = V + ((long)j * 256 + v) * k;
            for (int u = 0; u < k; u++) {
                float val = vec[u];
                sum_v[u] += val;
                sum_v2[u] += val * val;
            }
        }

        float inter = 0.0f;
        for (int u = 0; u < k; u++) {
            inter += sum_v[u] * sum_v[u] - sum_v2[u];
        }
        inter *= 0.5f;
        float logit = lin + inter;
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```