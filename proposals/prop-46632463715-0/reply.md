```hypothesis
Family: label-fm (Factorization Machine with per-feature embeddings).
Why: Adult has mixed ordinal/categorical features; FM captures pairwise interactions with O(d·k) parameters (k=embedding size), improving over linear models while staying faster than GBDT/MLP. The per-byte lookup tables keep inference cache-friendly.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2× label-linear.
```

```python
"""label-fm: Factorization Machine for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal -> z-scored (1 dim), categorical -> one-hot over training values.
FM: bias + linear (per encoded dim) + pairwise interactions via k-dim embeddings.
Hyperparameters (k, lr, epochs) chosen on last 20% of train.in (tuning split),
then retrained on all train. Deterministic (seed 1), single thread, stdlib+numpy."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
# hyperparameter grid for tuning split
K_GRID = [4, 8, 16]
LR_GRID = [1e-3, 3e-3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_features(card, X):
    """Return list of encoding matrices E_j (256 x dim_j) and total dim k."""
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # 256 x 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E)
    return enc


def fm_forward(enc, X, bias, W_lin, V, feature_offsets):
    """Compute FM logits for batch X (n x d bytes)."""
    n, d = X.shape
    k = W_lin.shape[0]
    # linear part: sum_j E_j[x_j] @ W_lin_segment
    lin = np.full(n, bias, dtype=np.float32)
    # factor part: sum_j E_j[x_j] @ V_segment  -> (n, k_emb)
    k_emb = V.shape[1]
    factor_sum = np.zeros((n, k_emb), dtype=np.float32)
    factor_sq_sum = np.zeros((n, k_emb), dtype=np.float32)
    for j in range(d):
        E = enc[j]
        off = feature_offsets[j]
        dim = E.shape[1]
        idx = X[:, j]
        # linear contribution
        lin += (E[idx] @ W_lin[off:off+dim]).sum(axis=1)
        # factor contribution
        V_seg = V[off:off+dim]  # dim x k_emb
        f = E[idx] @ V_seg       # n x k_emb
        factor_sum += f
        factor_sq_sum += f * f
    interaction = 0.5 * ((factor_sum * factor_sum).sum(axis=1) - factor_sq_sum.sum(axis=1))
    return lin + interaction


def train_fm(enc, X, y, k_emb, lr, l2, epochs, batch, rng):
    n, d = X.shape
    k = sum(E.shape[1] for E in enc)
    # parameters
    bias = 0.0
    W_lin = np.zeros(k, dtype=np.float32)
    V = (rng.uniform(-1, 1, (k, k_emb)) * math.sqrt(6.0 / k)).astype(np.float32)
    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_W, v_W = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    feature_offsets = np.cumsum([0] + [E.shape[1] for E in enc[:-1]])
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            # forward
            n_b = len(yb)
            lin = np.full(n_b, bias, dtype=np.float32)
            factor_sum = np.zeros((n_b, k_emb), dtype=np.float32)
            factor_sq_sum = np.zeros((n_b, k_emb), dtype=np.float32)
            # store per-feature contributions for backward
            f_contrib = []  # list of (n_b, k_emb)
            lin_contrib = []  # list of (n_b, dim)
            for j in range(d):
                E = enc[j]
                off = feature_offsets[j]
                dim = E.shape[1]
                xj = xb[:, j]
                E_x = E[xj]  # n_b x dim
                # linear
                w_seg = W_lin[off:off+dim]
                lc = E_x @ w_seg  # n_b
                lin += lc
                lin_contrib.append((E_x, w_seg, off, dim))
                # factor
                V_seg = V[off:off+dim]
                fc = E_x @ V_seg  # n_b x k_emb
                factor_sum += fc
                factor_sq_sum += fc * fc
                f_contrib.append((E_x, V_seg, off, dim))
            interaction = 0.5 * ((factor_sum * factor_sum).sum(axis=1) - factor_sq_sum.sum(axis=1))
            logits = lin + interaction
            # logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)  # n_b
            # backward
            # bias
            g_bias = grad.mean()
            # linear
            g_W = np.zeros_like(W_lin)
            for E_x, w_seg, off, dim in lin_contrib:
                g_W[off:off+dim] += (E_x.T @ grad) / n_b
            g_W += l2 * W_lin
            # factor
            g_V = np.zeros_like(V)
            for E_x, V_seg, off, dim in f_contrib:
                # dL/d(fc) = grad[:,None] * (factor_sum - fc)  (n_b x k_emb)
                d_fc = grad[:, None] * (factor_sum - fc)  # fc is the contribution of this feature
                g_V[off:off+dim] += (E_x.T @ d_fc) / n_b
            g_V += l2 * V
            # Adam updates
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= lr * (m_bias / (1 - beta1**t)) / (math.sqrt(v_bias / (1 - beta2**t)) + eps)
            # W_lin
            m_W = beta1 * m_W + (1 - beta1) * g_W
            v_W = beta2 * v_W + (1 - beta2) * g_W * g_W
            W_lin -= lr * (m_W / (1 - beta1**t)) / (np.sqrt(v_W / (1 - beta2**t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= lr * (m_V / (1 - beta1**t)) / (np.sqrt(v_V / (1 - beta2**t)) + eps)
    return bias, W_lin, V


def evaluate(enc, X, y, bias, W_lin, V, feature_offsets):
    logits = fm_forward(enc, X, bias, W_lin, V, feature_offsets)
    pred = (logits > 0).astype(np.int64)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # encoding on full train (will be used for final model)
    enc = encode_features(card, X)
    k = sum(E.shape[1] for E in enc)
    feature_offsets = np.cumsum([0] + [E.shape[1] for E in enc[:-1]])
    # split: last 20% for tuning
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc, best_params = -1, None
    for k_emb in K_GRID:
        for lr in LR_GRID:
            bias, W_lin, V = train_fm(enc, X_tr, y_tr, k_emb, lr, 1e-4,
                                      min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr))),
                                      BATCH, rng)
            acc = evaluate(enc, X_val, y_val, bias, W_lin, V, feature_offsets)
            if acc > best_acc:
                best_acc, best_params = acc, (k_emb, lr, bias, W_lin, V)
    k_emb, lr, bias, W_lin, V = best_params
    # retrain on full data with best params (same number of epochs as full-data schedule)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    bias, W_lin, V = train_fm(enc, X, y, k_emb, lr, 1e-4, epochs, BATCH, rng)
    # build per-feature lookup tables for inference
    # For each feature j and each byte value v (0..255):
    #   L_j[v] = E_j[v] @ W_lin_segment
    #   F_j[v] = E_j[v] @ V_segment  (k_emb floats)
    d = card["input"]["bytes"]
    L_tables = []
    F_tables = []
    dims = []
    for j in range(d):
        E = enc[j]
        off = feature_offsets[j]
        dim = E.shape[1]
        dims.append(dim)
        w_seg = W_lin[off:off+dim]
        V_seg = V[off:off+dim]
        L = (E @ w_seg).astype(np.float32)  # 256
        F = (E @ V_seg).astype(np.float32)  # 256 x k_emb
        L_tables.append(L)
        F_tables.append(F)
    # write weights.bin
    # magic 0x464D4C31 ("FML1"), d, k_emb, C(=2), bias, then per feature: dim, L[256], F[256*k_emb]
    magic = 0x464D4C31
    C = 2
    out = struct.pack("<4if", magic, d, k_emb, C, bias)
    for j in range(d):
        out += struct.pack("<i", dims[j])
        out += L_tables[j].tobytes()
        out += F_tables[j].tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (0 or 1).
 * Weights format: magic(0x464D4C31), d, k_emb, C, bias(float),
 *   then per feature: dim(int), L[256](float), F[256*k_emb](float). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    const uint32_t *hdu = (const uint32_t *)wb;
    if (nw < 20 || hdu[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdu[1], k_emb = hdu[2], C = hdu[3];
    if (C != 2 || k_emb < 1 || k_emb > 256) { fprintf(stderr, "bad weights params\n"); return 3; }
    const float *p = (const float *)(hdu + 4);
    float bias = *p++;
    // per-feature tables
    float **L = malloc(d * sizeof(float*));
    float **F = malloc(d * sizeof(float*));
    int *dims = malloc(d * sizeof(int));
    long expected = 20; // magic(4)+d(4)+k_emb(4)+C(4)+bias(4)
    for (int j = 0; j < d; j++) {
        if ((char*)p - (char*)wb + 4 > nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        int dim = *(const int32_t*)p; p = (const float*)((const char*)p + 4);
        dims[j] = dim;
        L[j] = (float*)p; p += 256;
        F[j] = (float*)p; p += 256 * k_emb;
        expected += 4 + 256*4 + 256*k_emb*4;
    }
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *factor_sum = calloc(k_emb, sizeof(float));
    float *factor_sq_sum = calloc(k_emb, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float lin = bias;
        memset(factor_sum, 0, k_emb * sizeof(float));
        memset(factor_sq_sum, 0, k_emb * sizeof(float));
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            lin += L[j][v];
            const float *fv = F[j] + v * k_emb;
            for (int u = 0; u < k_emb; u++) {
                float val = fv[u];
                factor_sum[u] += val;
                factor_sq_sum[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < k_emb; u++) {
            float s = factor_sum[u];
            inter += s * s - factor_sq_sum[u];
        }
        inter *= 0.5f;
        float logit = lin + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```