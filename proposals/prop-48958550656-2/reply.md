```hypothesis
Family: label-fm (Factorization Machine with linear term). Adult has 14 mixed ordinal/categorical features; FM captures pairwise interactions via low-rank embeddings (K=8) which linear models miss. Training uses Adam on binary cross-entropy, hyperparameters (K, LR) chosen on last 20% of train.in. Expected dev accuracy >0.8524 (label-linear) with inference cost ~O(d*K) ≈ 112 ops/item, far below label-gbdt. Failure if dev accuracy ≤0.8524 or instructions/item >2000.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
L2 = 1e-4
BATCH = 64
VAL_EPOCHS = 10
FULL_EPOCHS = 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def predict(X, bias, W_lin, V):
    n, d = X.shape
    K = V.shape[2]
    linear = bias + np.sum(W_lin[np.arange(d), X.T], axis=0)
    sum_v = np.zeros((n, K), dtype=np.float32)
    sum_sq_v = np.zeros((n, K), dtype=np.float32)
    for j in range(d):
        v_j = V[j, X[:, j], :]
        sum_v += v_j
        sum_sq_v += v_j * v_j
    fm = 0.5 * np.sum(sum_v * sum_v - sum_sq_v, axis=1)
    logits = linear + fm
    probs = 1.0 / (1.0 + np.exp(-logits))
    return (probs > 0.5).astype(np.int64)


def train_fm(X, y, K, LR, epochs, rng, X_val=None, y_val=None):
    n, d = X.shape
    W_lin = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)
    bias = np.float32(0.0)

    m_W = np.zeros_like(W_lin); v_W = np.zeros_like(W_lin)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    m_b = 0.0; v_b = 0.0
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            linear = bias + np.sum(W_lin[np.arange(d), x_batch.T], axis=0)
            sum_v = np.zeros((B, K), dtype=np.float32)
            sum_sq_v = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                v_j = V[j, x_batch[:, j], :]
                sum_v += v_j
                sum_sq_v += v_j * v_j
            fm = 0.5 * np.sum(sum_v * sum_v - sum_sq_v, axis=1)
            logits = linear + fm
            probs = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = (probs - y_batch).astype(np.float32)

            grad_b = np.mean(grad_logit)
            grad_W = np.zeros_like(W_lin)
            for j in range(d):
                np.add.at(grad_W[j], x_batch[:, j], grad_logit)
            grad_W /= B
            grad_W += L2 * W_lin

            grad_V = np.zeros_like(V)
            for j in range(d):
                cats = x_batch[:, j]
                v_j = V[j, cats, :]
                diff = sum_v - v_j
                g = diff * grad_logit[:, None]
                for i in range(B):
                    grad_V[j, cats[i]] += g[i]
            grad_V /= B
            grad_V += L2 * V

            t += 1
            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * grad_b * grad_b
            bias -= LR * (m_b / (1 - beta1 ** t)) / (np.sqrt(v_b / (1 - beta2 ** t)) + eps)

            m_W = beta1 * m_W + (1 - beta1) * grad_W
            v_W = beta2 * v_W + (1 - beta2) * grad_W * grad_W
            W_lin -= LR * (m_W / (1 - beta1 ** t)) / (np.sqrt(v_W / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    if X_val is not None:
        preds = predict(X_val, bias, W_lin, V)
        acc = np.mean(preds == y_val)
        return bias, W_lin, V, acc
    return bias, W_lin, V


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    val_size = n // 5
    train_size = n - val_size
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:], y[train_size:]

    hyperparams = [
        {"K": 4, "LR": 0.01},
        {"K": 8, "LR": 0.01},
        {"K": 16, "LR": 0.01},
        {"K": 4, "LR": 0.005},
        {"K": 8, "LR": 0.005},
        {"K": 16, "LR": 0.005},
    ]

    best_val_acc = -1.0
    best_hp = None
    for i, hp in enumerate(hyperparams):
        rng = np.random.default_rng(SEED + i + 1)
        bias, W_lin, V, val_acc = train_fm(X_train, y_train, hp["K"], hp["LR"], VAL_EPOCHS, rng, X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_hp = hp

    rng = np.random.default_rng(SEED + 100)
    bias, W_lin, V = train_fm(X, y, best_hp["K"], best_hp["LR"], FULL_EPOCHS, rng)

    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, best_hp["K"], C)
    out += struct.pack("<f", bias)
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *bias_ptr = (float *)(hd + 4);
    float *W_lin = bias_ptr + 1;
    float *V = W_lin + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_v[16], sum_sq_v[16];
    unsigned char cls;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = *bias_ptr;
        for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_sq_v[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            uint8_t cat = xi[j];
            int idx = j * 256 + cat;
            linear += W_lin[idx];
            float *v = V + (long)idx * K;
            for (int f = 0; f < K; f++) {
                sum_v[f] += v[f];
                sum_sq_v[f] += v[f] * v[f];
            }
        }
        float fm = 0.0f;
        for (int f = 0; f < K; f++) fm += sum_v[f] * sum_v[f] - sum_sq_v[f];
        fm *= 0.5f;
        float logit = linear + fm;
        float prob = 1.0f / (1.0f + expf(-logit));
        cls = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```