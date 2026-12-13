```hypothesis
We propose a factorization machine (FM) with low-rank pairwise interactions (family label-fm). The adult dataset has 14 mixed categorical/ordinal features; FMs capture feature interactions effectively while staying efficient. With latent dimension k=4, we expect to beat label-linear's 0.8524 accuracy with only ~2-3x its inference cost. If dev accuracy does not exceed label-linear, or if cost approaches label-mlp16, the trade-off fails.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Encodes all 14 columns as categorical (256 values).
Learns bias, linear weights, and latent vectors (dim k) per feature value.
Binary cross-entropy with Adam. Hyperparameters chosen on last 20% of train.in."""
import json, math, struct, sys
import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS_TUNE = 20
MAX_EPOCHS_FULL = 100
SAMPLES_PER_EPOCH = 600000  # for epoch limit heuristic

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def compute_logit(X, bias, w, V):
    """X: (n, d) uint8. Returns logits (n,)."""
    n, d = X.shape
    k = V.shape[2]
    logit = np.full(n, bias, dtype=np.float32)
    # linear part
    for j in range(d):
        logit += w[j, X[:, j]]
    # interaction part: 0.5 * (|sum V|^2 - sum |V|^2)
    s = np.zeros((n, k), dtype=np.float32)
    sum_sq = np.zeros(n, dtype=np.float32)
    for j in range(d):
        Vj = V[j, X[:, j]]  # (n, k)
        s += Vj
        sum_sq += np.sum(Vj * Vj, axis=1)
    interaction = 0.5 * (np.sum(s * s, axis=1) - sum_sq)
    logit += interaction
    return logit

def train_epoch(X, y, bias, w, V, lr, l2, rng, m_bias, v_bias, m_w, v_w, m_V, v_V, t):
    n = X.shape[0]
    order = rng.permutation(n)
    for start in range(0, n, BATCH):
        idx = order[start:start + BATCH]
        Xb, yb = X[idx], y[idx]
        n_b = len(yb)
        # forward
        logit = compute_logit(Xb, bias, w, V)
        p = sigmoid(logit)
        grad_logit = (p - yb).astype(np.float32)  # (n_b,)
        # gradients
        g_bias = grad_logit.mean()
        g_w = np.zeros_like(w)
        g_V = np.zeros_like(V)
        # linear gradients
        for j in range(Xb.shape[1]):
            vals = Xb[:, j]
            np.add.at(g_w[j], vals, grad_logit)
        # interaction gradients
        k = V.shape[2]
        s = np.zeros((n_b, k), dtype=np.float32)
        for j in range(Xb.shape[1]):
            s += V[j, Xb[:, j]]
        for j in range(Xb.shape[1]):
            Vj = V[j, Xb[:, j]]  # (n_b, k)
            # d/dV = grad_logit[:, None] * (s - Vj)
            g_Vj = grad_logit[:, None] * (s - Vj)
            np.add.at(g_V[j], Xb[:, j], g_Vj)
        # L2 regularization
        g_w += l2 * w
        g_V += l2 * V
        # Adam updates
        t += 1
        # bias
        m_bias = 0.9 * m_bias + 0.1 * g_bias
        v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
        m_hat = m_bias / (1 - 0.9 ** t)
        v_hat = v_bias / (1 - 0.999 ** t)
        bias -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # w
        m_w = 0.9 * m_w + 0.1 * g_w
        v_w = 0.999 * v_w + 0.001 * g_w * g_w
        m_hat = m_w / (1 - 0.9 ** t)
        v_hat = v_w / (1 - 0.999 ** t)
        w -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # V
        m_V = 0.9 * m_V + 0.1 * g_V
        v_V = 0.999 * v_V + 0.001 * g_V * g_V
        m_hat = m_V / (1 - 0.9 ** t)
        v_hat = v_V / (1 - 0.999 ** t)
        V -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return bias, w, V, m_bias, v_bias, m_w, v_w, m_V, v_V, t

def evaluate(X, y, bias, w, V):
    logit = compute_logit(X, bias, w, V)
    pred = (logit > 0).astype(np.int64)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20%
    n_tune = n // 5
    X_train, y_train = X[:-n_tune], y[:-n_tune]
    X_tune, y_tune = X[-n_tune:], y[-n_tune:]

    rng = np.random.default_rng(SEED)
    # hyperparameter grid
    k_choices = [2, 4, 8]
    lr_choices = [0.01, 0.03]
    l2_choices = [1e-4, 1e-3]
    best_acc = -1.0
    best_params = None
    best_state = None

    for k in k_choices:
        for lr in lr_choices:
            for l2 in l2_choices:
                # init
                bias = np.float32(0.0)
                w = np.zeros((d, 256), dtype=np.float32)
                V = rng.normal(0, 0.01, size=(d, 256, k)).astype(np.float32)
                m_bias = v_bias = np.float32(0.0)
                m_w = np.zeros_like(w); v_w = np.zeros_like(w)
                m_V = np.zeros_like(V); v_V = np.zeros_like(V)
                t = 0
                # train on tuning train split
                epochs = min(MAX_EPOCHS_TUNE, math.ceil(SAMPLES_PER_EPOCH / len(X_train)))
                for _ in range(epochs):
                    bias, w, V, m_bias, v_bias, m_w, v_w, m_V, v_V, t = train_epoch(
                        X_train, y_train, bias, w, V, lr, l2, rng,
                        m_bias, v_bias, m_w, v_w, m_V, v_V, t)
                acc = evaluate(X_tune, y_tune, bias, w, V)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_state = (bias.copy(), w.copy(), V.copy(),
                                  m_bias, v_bias, m_w.copy(), v_w.copy(), m_V.copy(), v_V.copy(), t)

    print(f"Best hyperparams: k={best_params[0]}, lr={best_params[1]}, l2={best_params[2]}, tune_acc={best_acc:.4f}", file=sys.stderr)
    k, lr, l2 = best_params
    bias, w, V, m_bias, v_bias, m_w, v_w, m_V, v_V, t = best_state
    # retrain on full data
    epochs = min(MAX_EPOCHS_FULL, math.ceil(SAMPLES_PER_EPOCH / n))
    for _ in range(epochs):
        bias, w, V, m_bias, v_bias, m_w, v_w, m_V, v_V, t = train_epoch(
            X, y, bias, w, V, lr, l2, rng,
            m_bias, v_bias, m_w, v_w, m_V, v_V, t)

    # write weights.bin
    # format: magic, d, k, C=2; float32 bias, w[d*256], V[d*256*k]
    magic = 0x464D5F31  # "FM_1"
    C = 2
    out = struct.pack("<4i", magic, d, k, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class index (0 or 1).
 * Weights format: int32 magic(0x464D5F31), d, k, C; float32 bias, w[d*256], V[d*256*k]. */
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d < 1 || k < 1 || k > 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *w = bias + 1;
    const float *V = w + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = *bias;
        for (int l = 0; l < k; l++) s[l] = 0.0f;
        float sum_sq = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += w[(long)j * 256 + v];
            const float *Vj = V + ((long)j * 256 + v) * k;
            for (int l = 0; l < k; l++) {
                float val = Vj[l];
                s[l] += val;
                sum_sq += val * val;
            }
        }
        float dot = 0.0f;
        for (int l = 0; l < k; l++) dot += s[l] * s[l];
        logit += 0.5f * (dot - sum_sq);
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```