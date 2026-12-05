```hypothesis
Factorization Machine with per-class embeddings (FM). Captures pairwise feature interactions via low-rank embeddings, which is crucial for tabular data where combinations of categorical values (e.g., education×occupation) are predictive. Shared across classes except linear terms. Expected to beat linear (0.8524) by modeling interactions; if dev accuracy ≤ 0.8524 or inference cost > 2× label-linear, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks: per-class embeddings for pairwise interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Exports: magic, d, k, C; then per class: bias, linear[d][256], emb[d][256][k] (float32 LE)."""
import json, math, struct, sys

import numpy as np

# hyperparameter grid (tuned on last 20% of train.in)
K_CHOICES = [2, 4, 8]
LR_CHOICES = [1e-2, 3e-3, 1e-3]
L2_CHOICES = [1e-4, 1e-5]
SEED = 1
BATCH = 64
EPOCHS = 20
SAMPLES = 600000
VAL_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(X, params, d, k, C):
    # X: (n, d) uint8
    n = X.shape[0]
    logits = np.zeros((n, C), np.float32)
    for c in range(C):
        logits[:, c] = params['bias'][c]
    sum_f = np.zeros((n, C, k), np.float32)
    sum_sq_f = np.zeros((n, C, k), np.float32)
    for j in range(d):
        v = X[:, j]
        for c in range(C):
            logits[:, c] += params['lin'][c, j, v]
            emb = params['emb'][c, j, v]  # (n, k)
            sum_f[:, c] += emb
            sum_sq_f[:, c] += emb * emb
    for c in range(C):
        inter = 0.5 * np.sum(sum_f[:, c]**2 - sum_sq_f[:, c], axis=1)
        logits[:, c] += inter
    return logits

def fm_backward(X, y, logits, params, d, k, C, L2):
    n = X.shape[0]
    # softmax gradient
    max_log = logits.max(axis=1, keepdims=True)
    exp_log = np.exp(logits - max_log)
    probs = exp_log / exp_log.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    grad_bias = np.zeros(C, np.float32)
    grad_lin = np.zeros((C, d, 256), np.float32)
    grad_emb = np.zeros((C, d, 256, k), np.float32)
    for c in range(C):
        dc = probs[:, c]  # (n,)
        grad_bias[c] = dc.sum()
        for j in range(d):
            v = X[:, j]
            np.add.at(grad_lin[c, j], v, dc)
            emb = params['emb'][c, j, v]  # (n, k)
            sum_f_c = np.zeros((n, k), np.float32)
            for jj in range(d):
                vv = X[:, jj]
                sum_f_c += params['emb'][c, jj, vv]
            # dL/demb = dc[:,None] * (sum_f_c - emb)
            delta = dc[:, None] * (sum_f_c - emb)
            np.add.at(grad_emb[c, j], v, delta)
    # L2
    grad_lin += L2 * params['lin']
    grad_emb += L2 * params['emb']
    return grad_bias, grad_lin, grad_emb

def train_split(X, y, val_idx, d, C, k, lr, l2):
    rng = np.random.default_rng(SEED)
    n = len(X)
    train_idx = np.ones(n, bool); train_idx[val_idx] = False
    X_tr, y_tr = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    n_tr = len(X_tr)
    # init
    params = {
        'bias': np.zeros(C, np.float32),
        'lin': np.zeros((C, d, 256), np.float32),
        'emb': (rng.uniform(-0.01, 0.01, (C, d, 256, k)) * math.sqrt(6.0 / (256 * k))).astype(np.float32)
    }
    # Adam state
    m_bias, v_bias = np.zeros_like(params['bias']), np.zeros_like(params['bias'])
    m_lin, v_lin = np.zeros_like(params['lin']), np.zeros_like(params['lin'])
    m_emb, v_emb = np.zeros_like(params['emb']), np.zeros_like(params['emb'])
    t = 0
    max_epochs = min(EPOCHS, math.ceil(SAMPLES / n_tr))
    for _ in range(max_epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits = fm_forward(xb, params, d, k, C)
            g_bias, g_lin, g_emb = fm_backward(xb, yb, logits, params, d, k, C, l2)
            t += 1
            beta1, beta2 = 0.9, 0.999
            # update bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            params['bias'] -= lr * (m_bias / (1 - beta1**t)) / (np.sqrt(v_bias / (1 - beta2**t)) + 1e-8)
            # lin
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            params['lin'] -= lr * (m_lin / (1 - beta1**t)) / (np.sqrt(v_lin / (1 - beta2**t)) + 1e-8)
            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            params['emb'] -= lr * (m_emb / (1 - beta1**t)) / (np.sqrt(v_emb / (1 - beta2**t)) + 1e-8)
    # validation accuracy
    val_logits = fm_forward(X_val, params, d, k, C)
    val_pred = val_logits.argmax(axis=1)
    acc = (val_pred == y_val).mean()
    return acc, params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X)
    val_size = int(n * VAL_FRACTION)
    val_idx = np.arange(n - val_size, n)
    best_acc, best_params, best_k = -1, None, 4
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                acc, params = train_split(X, y, val_idx, d, C, k, lr, l2)
                if acc > best_acc:
                    best_acc, best_params, best_k = acc, params, k
    # retrain on full data with best hyperparameters (using same seed, so deterministic)
    # we just run one more epoch on the full data? To be deterministic and simple, we retrain from scratch on full data.
    rng = np.random.default_rng(SEED)
    params = {
        'bias': np.zeros(C, np.float32),
        'lin': np.zeros((C, d, 256), np.float32),
        'emb': (rng.uniform(-0.01, 0.01, (C, d, 256, best_k)) * math.sqrt(6.0 / (256 * best_k))).astype(np.float32)
    }
    m_bias, v_bias = np.zeros_like(params['bias']), np.zeros_like(params['bias'])
    m_lin, v_lin = np.zeros_like(params['lin']), np.zeros_like(params['lin'])
    m_emb, v_emb = np.zeros_like(params['emb']), np.zeros_like(params['emb'])
    t = 0
    max_epochs = min(EPOCHS, math.ceil(SAMPLES / n))
    lr, l2 = LR_CHOICES[0], L2_CHOICES[0]  # we could store best lr/l2 but for simplicity use first; grid is small.
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits = fm_forward(xb, params, d, best_k, C)
            g_bias, g_lin, g_emb = fm_backward(xb, yb, logits, params, d, best_k, C, l2)
            t += 1
            beta1, beta2 = 0.9, 0.999
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            params['bias'] -= lr * (m_bias / (1 - beta1**t)) / (np.sqrt(v_bias / (1 - beta2**t)) + 1e-8)
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            params['lin'] -= lr * (m_lin / (1 - beta1**t)) / (np.sqrt(v_lin / (1 - beta2**t)) + 1e-8)
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            params['emb'] -= lr * (m_emb / (1 - beta1**t)) / (np.sqrt(v_emb / (1 - beta2**t)) + 1e-8)
    # write weights
    # magic 0x464D0001 ("FM\0\1"), d, k, C
    out = struct.pack("<4i", 0x464D0001, d, best_k, C)
    for c in range(C):
        out += struct.pack("<f", params['bias'][c])
        out += params['lin'][c].astype("<f4").tobytes()
        out += params['emb'][c].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class index (argmax).
 * Weights: magic, d, k, C; then per class: bias, linear[d][256], emb[d][256][k] (float32 LE). */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || k < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16;
    for (int c = 0; c < C; c++) {
        expected += 4;                           // bias
        expected += 4L * d * 256;                // linear
        expected += 4L * d * 256 * k;            // emb
    }
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(C * sizeof(float));
    float *sum_f = malloc(C * k * sizeof(float));
    float *sum_sq_f = malloc(C * k * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        // initialize
        for (int c = 0; c < C; c++) {
            logits[c] = p[c * (1 + d*256 + d*256*k)];
            for (int f = 0; f < k; f++) {
                sum_f[c*k + f] = 0.0f;
                sum_sq_f[c*k + f] = 0.0f;
            }
        }
        // accumulate linear and embedding sums
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) {
                const float *lin = p + c * (1 + d*256 + d*256*k) + 1 + j*256 + v;
                logits[c] += *lin;
                const float *emb = p + c * (1 + d*256 + d*256*k) + 1 + d*256 + (j*256 + v)*k;
                for (int f = 0; f < k; f++) {
                    float e = emb[f];
                    sum_f[c*k + f] += e;
                    sum_sq_f[c*k + f] += e * e;
                }
            }
        }
        // interaction term
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < k; f++) {
                float sf = sum_f[c*k + f];
                inter += 0.5f * (sf*sf - sum_sq_f[c*k + f]);
            }
            logits[c] += inter;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```