```hypothesis
Family: label-fm (Factorization Machine with rank-K interactions).
Why: Adult income has strong pairwise interactions (e.g., education×occupation, marital×relationship). FM captures all pairwise interactions in O(d·K) time via low-rank factorization, adding minimal overhead to a linear model. With K=4, inference cost ~2–3× label-linear but should exceed 0.858 accuracy.
Failure: If dev accuracy ≤ 0.8524 or Ir/item > 2500, the interaction benefit does not justify the cost.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic=0x464D3131, d, K, C; float32 W_lin[d][256][C], V[d][256][K], bias[C]."""
import json, math, struct, sys

import numpy as np

# Tuning candidates for rank K
K_CANDIDATES = [2, 4, 8, 16]
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 256
SAMPLES = 600000
MAX_EPOCHS = 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x464D3131  # "FM11"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def evaluate(W_lin, V, bias, X, y, K):
    n = X.shape[0]
    d = X.shape[1]
    C = bias.shape[0]
    lin = np.zeros((n, C), np.float32)
    for j in range(d):
        v = X[:, j]
        lin += W_lin[j, v, :]
    sumV = np.zeros((n, K), np.float32)
    sumSqV = np.zeros((n, K), np.float32)
    for j in range(d):
        v = X[:, j]
        V_jv = V[j, v, :]
        sumV += V_jv
        sumSqV += V_jv * V_jv
    inter = 0.5 * np.sum(sumV * sumV - sumSqV, axis=1)
    scores = lin + inter[:, None] + bias[None, :]
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def train_fm(K, X, y, epochs, rng):
    n, d = X.shape
    C = 2
    # Initialize parameters
    W_lin = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    # Adam state
    m_W = np.zeros_like(W_lin); v_W = np.zeros_like(W_lin)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    m_b = np.zeros_like(bias); v_b = np.zeros_like(bias)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)
            # Forward
            lin = np.zeros((B, C), np.float32)
            for j in range(d):
                v = xb[:, j]
                lin += W_lin[j, v, :]
            sumV = np.zeros((B, K), np.float32)
            sumSqV = np.zeros((B, K), np.float32)
            for j in range(d):
                v = xb[:, j]
                V_jv = V[j, v, :]
                sumV += V_jv
                sumSqV += V_jv * V_jv
            inter = 0.5 * np.sum(sumV * sumV - sumSqV, axis=1)
            scores = lin + inter[:, None] + bias[None, :]
            # Softmax
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            # Backward
            dscores = probs
            dscores[np.arange(B), yb] -= 1.0
            dscores /= B
            # Linear gradient
            dW_lin = np.zeros_like(W_lin)
            for j in range(d):
                v = xb[:, j]
                for c in range(C):
                    dW_lin[j, :, c] += np.bincount(v, weights=dscores[:, c], minlength=256)
            # Interaction gradient
            dinter = dscores.sum(axis=1)
            dV = np.zeros_like(V)
            for j in range(d):
                v = xb[:, j]
                V_jv = V[j, v, :]
                diff = sumV - V_jv
                grad_V = dinter[:, None] * diff
                for f in range(K):
                    dV[j, :, f] += np.bincount(v, weights=grad_V[:, f], minlength=256)
            # Bias gradient
            dbias = dscores.sum(axis=0)
            # L2 regularization
            dW_lin += 2 * L2 * W_lin
            dV += 2 * L2 * V
            dbias += 2 * L2 * bias
            # Adam update
            t += 1
            # W_lin
            m_W = BETA1 * m_W + (1 - BETA1) * dW_lin
            v_W = BETA2 * v_W + (1 - BETA2) * dW_lin * dW_lin
            m_hat = m_W / (1 - BETA1 ** t)
            v_hat = v_W / (1 - BETA2 ** t)
            W_lin -= LR * m_hat / (np.sqrt(v_hat) + EPS)
            # V
            m_V = BETA1 * m_V + (1 - BETA1) * dV
            v_V = BETA2 * v_V + (1 - BETA2) * dV * dV
            m_hat = m_V / (1 - BETA1 ** t)
            v_hat = v_V / (1 - BETA2 ** t)
            V -= LR * m_hat / (np.sqrt(v_hat) + EPS)
            # bias
            m_b = BETA1 * m_b + (1 - BETA1) * dbias
            v_b = BETA2 * v_b + (1 - BETA2) * dbias * dbias
            m_hat = m_b / (1 - BETA1 ** t)
            v_hat = v_b / (1 - BETA2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + EPS)
    return W_lin, V, bias


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 14 and C == 2

    rng = np.random.default_rng(SEED)
    n_total = X.shape[0]
    tune_size = n_total // 5
    train_size = n_total - tune_size
    X_train, y_train = X[:train_size], y[:train_size]
    X_tune, y_tune = X[train_size:], y[train_size:]

    # Tune K on tuning split
    tune_epochs = min(20, math.ceil(SAMPLES / train_size))
    best_K, best_acc = K_CANDIDATES[0], -1.0
    for K in K_CANDIDATES:
        W_lin, V, bias = train_fm(K, X_train, y_train, tune_epochs, rng)
        acc = evaluate(W_lin, V, bias, X_tune, y_tune, K)
        if acc > best_acc:
            best_acc, best_K = acc, K

    # Final training on all data
    final_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_total))
    W_lin, V, bias = train_fm(best_K, X, y, final_epochs, rng)

    # Export weights
    header = struct.pack("<4i", MAGIC, d, best_K, C)
    out = header + W_lin.astype("<f4").tobytes() + V.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * C + (long)d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_lin = (const float *)(hd + 4);
    const float *V = W_lin + (long)d * 256 * C;
    const float *bias = V + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sumV[64], sumSqV[64], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        scores[0] = bias[0]; scores[1] = bias[1];
        for (int f = 0; f < K; f++) { sumV[f] = 0.0f; sumSqV[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *w = W_lin + ((long)j * 256 + v) * C;
            scores[0] += w[0]; scores[1] += w[1];
            const float *vvec = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = vvec[f];
                sumV[f] += val;
                sumSqV[f] += val * val;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += sumV[f] * sumV[f] - sumSqV[f];
        inter *= 0.5f;
        scores[0] += inter; scores[1] += inter;
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```