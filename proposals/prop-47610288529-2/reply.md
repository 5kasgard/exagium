```hypothesis
Factorization Machine (degree-2) learns all pairwise column interactions via low-rank factors (k=4).
Adult income depends strongly on crosses (education×occupation, marital×relationship, capital-gain×hours).
FM adds only ~14×k=56 multiply-adds per item over linear, so Ir/item ~1000.
If dev accuracy ≤0.8524 or Ir/item >1500, the family does not justify its complexity.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split: last 20% of train.in)
K = 4
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 20
TUNE_EPOCHS, TUNE_FRAC = 10, 0.2
GRID_K = [2, 4, 8]
GRID_L2 = [1e-4, 1e-3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_tune(X, y, frac):
    n = X.shape[0]
    cut = int(n * (1 - frac))
    return X[:cut], y[:cut], X[cut:], y[cut:]


def init_params(d, K, rng):
    # bias, linear[d][256], factors[d][256][K]
    bias = np.float32(0.0)
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    factors = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    return bias, linear, factors


def forward(X, bias, linear, factors):
    n, d = X.shape
    K = factors.shape[2]
    # linear part
    lin = bias + np.sum(linear[np.arange(d), X.T], axis=0)  # (n,)
    # FM interaction: 0.5 * ( (sum v)^2 - sum v^2 )
    v_sum = np.zeros((n, K), np.float32)
    v_sq_sum = np.zeros((n, K), np.float32)
    for j in range(d):
        v = factors[j, X[:, j]]  # (n, K)
        v_sum += v
        v_sq_sum += v * v
    inter = 0.5 * np.sum(v_sum * v_sum - v_sq_sum, axis=1)
    return lin + inter  # logits


def loss_grad(X, y, bias, linear, factors):
    n, d = X.shape
    K = factors.shape[2]
    logits = forward(X, bias, linear, factors)
    # binary cross-entropy with logits
    max_logits = np.maximum(logits, 0)
    log_exp = max_logits + np.log(np.exp(-max_logits) + np.exp(logits - max_logits))
    loss = np.mean(log_exp - logits * y)
    # gradients
    sig = 1.0 / (1.0 + np.exp(-logits))  # (n,)
    grad = (sig - y).astype(np.float32) / n  # (n,)
    # bias grad
    g_bias = float(grad.sum())
    # linear grad
    g_linear = np.zeros_like(linear)
    for j in range(d):
        np.add.at(g_linear[j], X[:, j], grad)
    # factors grad
    v_sum = np.zeros((n, K), np.float32)
    for j in range(d):
        v_sum += factors[j, X[:, j]]
    g_factors = np.zeros_like(factors)
    for j in range(d):
        v_j = factors[j, X[:, j]]  # (n, K)
        # d inter / d v_j = v_sum - v_j
        g_v = grad[:, None] * (v_sum - v_j)  # (n, K)
        np.add.at(g_factors[j], X[:, j], g_v)
    return loss, g_bias, g_linear, g_factors


def train_loop(X, y, bias, linear, factors, epochs, rng, states=None):
    n = X.shape[0]
    if states is None:
        states = [(np.zeros_like(linear), np.zeros_like(linear)),
                  (np.zeros_like(factors), np.zeros_like(factors))]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            loss, g_bias, g_lin, g_fac = loss_grad(Xb, yb, bias, linear, factors)
            # Adam on linear
            m_l, v_l = states[0]
            t += 1
            m_l *= 0.9; m_l += 0.1 * g_lin
            v_l *= 0.999; v_l += 0.001 * g_lin * g_lin
            m_hat = m_l / (1 - 0.9 ** t)
            v_hat = v_l / (1 - 0.999 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + 1e-8) - LR * L2 * linear
            # Adam on factors
            m_f, v_f = states[1]
            m_f *= 0.9; m_f += 0.1 * g_fac
            v_f *= 0.999; v_f += 0.001 * g_fac * g_fac
            m_hat = m_f / (1 - 0.9 ** t)
            v_hat = v_f / (1 - 0.999 ** t)
            factors -= LR * m_hat / (np.sqrt(v_hat) + 1e-8) - LR * L2 * factors
            # bias (no L2)
            bias -= LR * g_bias
    return bias, linear, factors, states


def accuracy(X, y, bias, linear, factors):
    logits = forward(X, bias, linear, factors)
    pred = (logits > 0).astype(np.int64)
    return float((pred == y).mean())


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    # Split tuning
    X_tr, y_tr, X_tune, y_tune = split_tune(X_all, y_all, TUNE_FRAC)

    best_acc, best_cfg, best_params = -1, None, None
    for K in GRID_K:
        for L2 in GRID_L2:
            # Train on 80%
            bias, linear, factors = init_params(d, K, rng)
            states = [(np.zeros_like(linear), np.zeros_like(linear)),
                      (np.zeros_like(factors), np.zeros_like(factors))]
            bias, linear, factors, _ = train_loop(X_tr, y_tr, bias, linear, factors, TUNE_EPOCHS, rng, states)
            acc = accuracy(X_tune, y_tune, bias, linear, factors)
            if acc > best_acc:
                best_acc, best_cfg = acc, (K, L2)
                best_params = (bias.copy(), linear.copy(), factors.copy())

    K, L2 = best_cfg
    # Retrain on all data with best config for full epochs
    rng = np.random.default_rng(SEED)
    bias, linear, factors = init_params(d, K, rng)
    states = [(np.zeros_like(linear), np.zeros_like(linear)),
              (np.zeros_like(factors), np.zeros_like(factors))]
    bias, linear, factors, _ = train_loop(X_all, y_all, bias, linear, factors, EPOCHS, rng, states)

    # Pack weights: magic, d, K, C; bias; linear[d][256]; factors[d][256][K]
    magic = 0x464D3231  # "FM21"
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += factors.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *factors = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v_sum = malloc(sizeof(float) * K);
    float *v_sq_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias;
        for (int c = 0; c < K; c++) v_sum[c] = v_sq_sum[c] = 0.0f;

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            logit += linear[(long)j * 256 + v];
            const float *f = factors + ((long)j * 256 + v) * K;
            for (int c = 0; c < K; c++) {
                float fv = f[c];
                v_sum[c] += fv;
                v_sq_sum[c] += fv * fv;
            }
        }

        float inter = 0.0f;
        for (int c = 0; c < K; c++) inter += v_sum[c] * v_sum[c] - v_sq_sum[c];
        logit += 0.5f * inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```