```hypothesis
Factorization Machines (FM) model pairwise feature interactions via low-rank embeddings, which are crucial for tabular data with mixed categorical/ordinal features. On Adult, FM should outperform linear models and match or beat GBT (0.8664) with lower inference cost due to O(d*K) computation. If dev accuracy ≤ 0.8664 or instructions/item > 7570, the hypothesis fails.
```

```python
"""Factorization Machine family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D4C31, d, K, C; float32 bias[C], linear[C][d][256], embed[C][d][256][K]."""
import json, math, struct, sys

import numpy as np

SEED = 1
GRID_K = [8, 16, 32]
GRID_LR = [0.01, 0.03, 0.1]
EPOCHS_TUNE = 30
EPOCHS_FULL = 50
BATCH = 256
L2 = 1e-4
VAL_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(X, bias, linear, embed):
    # X: (n, d) uint8
    n, d = X.shape
    C, _, _, K = embed.shape
    logits = np.zeros((n, C), np.float32)
    for c in range(C):
        logits[:, c] = bias[c]
        # linear part
        for j in range(d):
            logits[:, c] += linear[c, j, X[:, j]]
        # pairwise part: 0.5 * sum_f ( (sum_j e_{j,f})^2 - sum_j e_{j,f}^2 )
        s = np.zeros((n, K), np.float32)
        s2 = np.zeros((n, K), np.float32)
        for j in range(d):
            e = embed[c, j, X[:, j]]  # (n, K)
            s += e
            s2 += e * e
        logits[:, c] += 0.5 * np.sum(s * s - s2, axis=1)
    return logits

def softmax_cross_entropy(logits, y):
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad

def train_fm(X_tr, y_tr, X_val, y_val, K, lr, epochs, rng):
    n, d = X_tr.shape
    C = 2
    # init
    bias = np.zeros(C, np.float32)
    linear = np.zeros((C, d, 256), np.float32)
    embed = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)
    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            # forward
            logits = fm_forward(Xb, bias, linear, embed)
            loss, g_logits = softmax_cross_entropy(logits, yb)  # (B, C)
            B = len(yb)
            # gradients
            g_bias = g_logits.sum(axis=0)  # (C,)
            g_linear = np.zeros_like(linear)
            g_embed = np.zeros_like(embed)
            for c in range(C):
                # linear grad
                for j in range(d):
                    vals = Xb[:, j]
                    np.add.at(g_linear[c, j], vals, g_logits[:, c])
                # pairwise grad
                s = np.zeros((B, K), np.float32)
                for j in range(d):
                    s += embed[c, j, Xb[:, j]]
                for j in range(d):
                    e = embed[c, j, Xb[:, j]]  # (B, K)
                    g_e = (s - e) * g_logits[:, c, None]  # (B, K)
                    np.add.at(g_embed[c, j], Xb[:, j], g_e)
            # L2 regularization
            g_linear += L2 * linear
            g_embed += L2 * embed
            # Adam update
            t += 1
            for param, grad, m, v in [
                (bias, g_bias, m_bias, v_bias),
                (linear, g_linear, m_lin, v_lin),
                (embed, g_embed, m_emb, v_emb)
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
    # validation accuracy
    val_logits = fm_forward(X_val, bias, linear, embed)
    val_pred = val_logits.argmax(axis=1)
    return (val_pred == y_val).mean(), (bias, linear, embed)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X)
    val_size = int(n * VAL_FRAC)
    X_tr, y_tr = X[:-val_size], y[:-val_size]
    X_val, y_val = X[-val_size:], y[-val_size:]

    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_model = -1, None, None
    for K in GRID_K:
        for lr in GRID_LR:
            trial_rng = np.random.default_rng(SEED + K * 1000 + int(lr * 10000))
            acc, model = train_fm(X_tr, y_tr, X_val, y_val, K, lr, EPOCHS_TUNE, trial_rng)
            if acc > best_acc:
                best_acc, best_params, best_model = acc, (K, lr), model
    print(f"Best tuning: K={best_params[0]}, lr={best_params[1]}, val_acc={best_acc:.4f}", file=sys.stderr)

    # retrain on full data
    K, lr = best_params
    final_rng = np.random.default_rng(SEED + 999)
    _, final_model = train_fm(X, y, X[:1], y[:1], K, lr, EPOCHS_FULL, final_rng)
    bias, linear, embed = final_model

    # write weights
    MAGIC = 0x464D4C31
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N */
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
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L * (C + C * d * 256 + C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed = linear + C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit[2] = {bias[0], bias[1]};
        // linear part
        for (int c = 0; c < 2; c++) {
            for (int j = 0; j < d; j++) {
                logit[c] += linear[(c * d + j) * 256 + xi[j]];
            }
        }
        // pairwise part
        for (int c = 0; c < 2; c++) {
            float sum_f[64] = {0};
            float sum2_f[64] = {0};
            for (int j = 0; j < d; j++) {
                const float *e = embed + ((c * d + j) * 256 + xi[j]) * K;
                for (int f = 0; f < K; f++) {
                    float val = e[f];
                    sum_f[f] += val;
                    sum2_f[f] += val * val;
                }
            }
            for (int f = 0; f < K; f++) {
                logit[c] += 0.5f * (sum_f[f] * sum_f[f] - sum2_f[f]);
            }
        }

        unsigned char best = logit[1] > logit[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```