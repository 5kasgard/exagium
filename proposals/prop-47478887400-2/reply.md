```hypothesis
We propose a Factorization Machine (FM) family, "label-fm", which adds low-rank pairwise interactions to a linear model. The Adult dataset has categorical features with many values; FMs capture feature interactions effectively with O(k*d) parameters and inference cost. With k=4-8, we expect to beat label-linear (0.8524) while keeping inference cost close to linear (label-linear: 719 Ir/item; label-mlp16: 2325 Ir/item). If dev accuracy does not exceed 0.855 or inference cost exceeds 1500 Ir/item, the model does not meet its goal.
```
```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid for tuning (last 20% of train.in in file order)
GRID = {
    "k": [2, 4, 8, 16],
    "lr": [0.01, 0.03, 0.1],
    "l2": [1e-4, 1e-3],
}
BATCH = 256
MAX_EPOCHS = 50
PATIENCE = 5
BASE_SEED = 12345

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(X, bias, linear, factor):
    """X: (n, d) uint8. Returns logits (n,)."""
    n, d = X.shape
    k = factor.shape[2]
    # linear part
    lin = bias + np.sum(linear[np.arange(d), X.T], axis=0)  # (n,)
    # interaction part
    # factor shape (d, 256, k)
    V = factor[np.arange(d), X.T, :]  # (d, n, k)
    sum_V = np.sum(V, axis=0)         # (n, k)
    sum_V2 = np.sum(V * V, axis=0)    # (n, k)
    inter = 0.5 * np.sum(sum_V * sum_V - sum_V2, axis=1)  # (n,)
    return lin + inter

def fm_loss_grad(X, y, bias, linear, factor, l2):
    """Compute loss and gradients for a batch. Returns (loss, grad_bias, grad_linear, grad_factor)."""
    n, d = X.shape
    k = factor.shape[2]
    # forward
    V = factor[np.arange(d), X.T, :]  # (d, n, k)
    sum_V = np.sum(V, axis=0)         # (n, k)
    sum_V2 = np.sum(V * V, axis=0)    # (n, k)
    inter = 0.5 * np.sum(sum_V * sum_V - sum_V2, axis=1)  # (n,)
    lin = bias + np.sum(linear[np.arange(d), X.T], axis=0)  # (n,)
    logits = lin + inter
    # binary cross-entropy gradient wrt logits
    p = sigmoid(logits)
    g = p - y  # (n,)
    loss = np.mean(np.log(1 + np.exp(-logits)) + (1 - y) * logits)  # stable? Use log1p
    # Actually use: max(logits,0) - logits*y + log(1+exp(-abs(logits)))
    loss = np.mean(np.maximum(logits, 0) - logits * y + np.log1p(np.exp(-np.abs(logits))))
    # gradients
    grad_bias = np.mean(g)
    # linear gradients: for each feature j, value v, sum g[i] where X[i,j]==v
    grad_linear = np.zeros_like(linear)
    for j in range(d):
        vals = X[:, j]
        np.add.at(grad_linear[j], vals, g)
    grad_linear /= n
    grad_linear += l2 * linear
    # factor gradients
    grad_factor = np.zeros_like(factor)
    # For each factor f, we need (sum_V[:,f] - V[j,:,f]) * g
    # Loop over features for simplicity (d=14 small)
    for j in range(d):
        vals = X[:, j]  # (n,)
        V_j = factor[j, vals, :]  # (n, k)
        # g shape (n,), need (n,k) multiplier: (sum_V - V_j) * g[:,None]
        mult = (sum_V - V_j) * g[:, None]  # (n, k)
        # accumulate into grad_factor[j, vals, :]
        np.add.at(grad_factor[j], vals, mult)
    grad_factor /= n
    grad_factor += l2 * factor
    return loss, grad_bias, grad_linear, grad_factor

def train_fm(X_train, y_train, X_val, y_val, k, lr, l2, seed):
    n, d = X_train.shape
    rng = np.random.default_rng(seed)
    # initialize
    bias = 0.0
    linear = rng.normal(0, 0.01, size=(d, 256)).astype(np.float32)
    factor = rng.normal(0, 0.01, size=(d, 256, k)).astype(np.float32)
    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_fac, v_fac = np.zeros_like(factor), np.zeros_like(factor)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val_loss = float('inf')
    best_params = None
    patience = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            loss, g_bias, g_lin, g_fac = fm_loss_grad(Xb, yb, bias, linear, factor, l2)
            t += 1
            # Adam update
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            m_fac = beta1 * m_fac + (1 - beta1) * g_fac
            v_fac = beta2 * v_fac + (1 - beta2) * g_fac * g_fac
            bias -= lr * (m_bias / (1 - beta1**t)) / (np.sqrt(v_bias / (1 - beta2**t)) + eps)
            linear -= lr * (m_lin / (1 - beta1**t)) / (np.sqrt(v_lin / (1 - beta2**t)) + eps)
            factor -= lr * (m_fac / (1 - beta1**t)) / (np.sqrt(v_fac / (1 - beta2**t)) + eps)
        # validation
        val_logits = fm_forward(X_val, bias, linear, factor)
        val_p = sigmoid(val_logits)
        val_loss = np.mean(np.maximum(val_logits, 0) - val_logits * y_val + np.log1p(np.exp(-np.abs(val_logits))))
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_params = (bias.copy(), linear.copy(), factor.copy())
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break
    if best_params is not None:
        bias, linear, factor = best_params
    return bias, linear, factor, best_val_loss

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    n = X.shape[0]
    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    # grid search
    best_score = float('inf')
    best_hp = None
    best_params = None
    hp_list = []
    for k in GRID["k"]:
        for lr in GRID["lr"]:
            for l2 in GRID["l2"]:
                hp_list.append((k, lr, l2))
    for i, (k, lr, l2) in enumerate(hp_list):
        seed = BASE_SEED + i
        bias, linear, factor, val_loss = train_fm(X_tr, y_tr, X_val, y_val, k, lr, l2, seed)
        if val_loss < best_score:
            best_score = val_loss
            best_hp = (k, lr, l2)
            best_params = (bias, linear, factor)
    # retrain on full data with best hyperparameters
    k, lr, l2 = best_hp
    bias, linear, factor, _ = train_fm(X, y, X_val, y_val, k, lr, l2, seed=1)
    # save weights
    # format: magic(4), d(4), k(4), C(4), bias(4), linear(d*256), factor(d*256*k)
    magic = 0x464D3031  # 'FM01'
    total_floats = 1 + d * 256 + d * 256 * k
    expected_bytes = 16 + 4 * total_floats
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += factor.astype("<f4").tobytes()
    assert len(out) == expected_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3031) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k < 1 || k > 32) { fprintf(stderr, "bad weights header\n"); return 3; }
    long total_floats = 1L + (long)d * 256 + (long)d * 256 * k;
    if (nw != 16 + 4 * total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *factor = linear + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * k);
    float *sum_V2 = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = bias[0];
        // linear part
        for (int j = 0; j < d; j++) logit += linear[(long)j * 256 + xi[j]];
        // interaction part
        memset(sum_V, 0, sizeof(float) * k);
        memset(sum_V2, 0, sizeof(float) * k);
        for (int j = 0; j < d; j++) {
            const float *v = factor + ((long)j * 256 + xi[j]) * k;
            for (int f = 0; f < k; f++) {
                float val = v[f];
                sum_V[f] += val;
                sum_V2[f] += val * val;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) inter += sum_V[f] * sum_V[f] - sum_V2[f];
        logit += 0.5f * inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_V); free(sum_V2);
    return 0;
}
```