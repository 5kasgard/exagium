```hypothesis
Family: label-fm (Factorization Machine of degree 2). 
Why: The Adult dataset has strong feature interactions (e.g., education × occupation) that linear models miss. FM captures pairwise interactions via low-rank latent vectors (K=8), adding only ~30K parameters. It is faster than GBDT/MLP at inference (O(d*K) per item) and should beat label-linear (0.8524) by modeling interactions. 
Failure indication: If dev accuracy ≤ 0.8524 or inference cost exceeds label-linear by >2x, the model does not meet its goals.
```

```python
import json, math, struct, sys

import numpy as np


def read_records(path):
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4 : i + 4 + k])
        i += 4 + k
    return out


def train_fm(X, y, K, epochs, lr, L2, batch, seed):
    n, d = X.shape
    num_features = d * 256
    rng = np.random.default_rng(seed)
    bias = 0.0
    linear = np.zeros(num_features, dtype=np.float32)
    V = rng.normal(0, 0.01, size=(num_features, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_linear = np.zeros_like(linear)
    v_linear = np.zeros_like(linear)
    m_V = np.zeros_like(V)
    v_V = np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    col_offsets = np.arange(d) * 256  # (d,)

    for epoch in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch):
            idx = order[start : start + batch]
            batch_X = X[idx]  # (bsz, d)
            batch_y = y[idx]  # (bsz,)
            bsz = len(idx)

            # Feature indices for all examples: (bsz, d)
            feat_indices = batch_X + col_offsets  # broadcasting

            # Linear part: (bsz,)
            lin = bias + np.sum(linear[feat_indices], axis=1)

            # Interaction part: (bsz,)
            inter = np.zeros(bsz, dtype=np.float32)
            for f in range(K):
                v_f = V[:, f]  # (num_features,)
                v_gathered = v_f[feat_indices]  # (bsz, d)
                sum_v = np.sum(v_gathered, axis=1)
                sum_v2 = np.sum(v_gathered * v_gathered, axis=1)
                inter += 0.5 * (sum_v * sum_v - sum_v2)

            logit = lin + inter
            pred = 1.0 / (1.0 + np.exp(-logit))
            g = pred - batch_y  # (bsz,)

            # Gradient for bias
            g_bias = np.mean(g)

            # Gradient for linear
            g_linear = np.zeros_like(linear)
            np.add.at(g_linear, feat_indices.ravel(), np.repeat(g, d))
            g_linear /= bsz

            # Gradient for V
            g_V = np.zeros_like(V)
            for f in range(K):
                v_f = V[:, f]
                v_gathered = v_f[feat_indices]  # (bsz, d)
                sum_v = np.sum(v_gathered, axis=1)  # (bsz,)
                grad = g[:, np.newaxis] * (sum_v[:, np.newaxis] - v_gathered)
                np.add.at(g_V[:, f], feat_indices.ravel(), grad.ravel())
            g_V /= bsz

            # L2 regularization
            g_linear += L2 * linear
            g_V += L2 * V

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= lr * m_hat / (np.sqrt(v_hat) + eps)

            # linear
            m_linear = beta1 * m_linear + (1 - beta1) * g_linear
            v_linear = beta2 * v_linear + (1 - beta2) * g_linear * g_linear
            m_hat = m_linear / (1 - beta1 ** t)
            v_hat = v_linear / (1 - beta2 ** t)
            linear -= lr * m_hat / (np.sqrt(v_hat) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return {"bias": bias, "linear": linear, "V": V}


def evaluate_fm(model, X, y):
    n, d = X.shape
    bias = model["bias"]
    linear = model["linear"]
    V = model["V"]
    K = V.shape[1]
    correct = 0
    for i in range(n):
        x = X[i]
        feat_indices = np.arange(d) * 256 + x
        lin = bias + linear[feat_indices].sum()
        inter = 0.0
        for f in range(K):
            v_f = V[feat_indices, f]
            sum_v = v_f.sum()
            sum_v2 = (v_f * v_f).sum()
            inter += 0.5 * (sum_v * sum_v - sum_v2)
        logit = lin + inter
        pred = 1 if logit > 0 else 0
        if pred == y[i]:
            correct += 1
    return correct / n


def save_model(model, path):
    bias = model["bias"]
    linear = model["linear"]
    V = model["V"]
    d = 14
    K = V.shape[1]
    magic = 0x464D3231  # "FM21"
    header = struct.pack("<4i", magic, d, K, 2)
    with open(path, "wb") as f:
        f.write(header)
        f.write(np.array([bias], dtype=np.float32).tobytes())
        f.write(linear.astype(np.float32).tobytes())
        f.write(V.astype(np.float32).tobytes())


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_records = read_records(sys.argv[2])
    y_records = read_records(sys.argv[3])
    X = np.frombuffer(b"".join(X_records), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_records], dtype=np.int64)
    n = X.shape[0]

    # Tuning split: last 20%
    tune_size = n // 5
    train_X, tune_X = X[:-tune_size], X[-tune_size:]
    train_y, tune_y = y[:-tune_size], y[-tune_size:]

    # Hyperparameter search on tuning split
    best_acc = -1.0
    best_K = 8
    for K in [4, 8, 16]:
        model = train_fm(train_X, train_y, K, epochs=10, lr=0.01, L2=1e-4, batch=256, seed=1 + K)
        acc = evaluate_fm(model, tune_X, tune_y)
        print(f"K={K}, tune_acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_K = K

    print(f"Selected K={best_K}", file=sys.stderr)

    # Retrain on full data
    final_model = train_fm(X, y, best_K, epochs=30, lr=0.01, L2=1e-4, batch=256, seed=1)
    save_model(final_model, sys.argv[4])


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
    if (d != 14 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long num_features = (long)d * 256;
    long expected = 16 + 4 + 4 * num_features + 4 * num_features * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *V = linear + num_features;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear_sum = bias[0];
        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            linear_sum += linear[idx];
        }

        float inter_sum = 0.0f;
        for (int f = 0; f < K; f++) {
            float sum_v = 0.0f, sum_v2 = 0.0f;
            for (int j = 0; j < d; j++) {
                int idx = j * 256 + xi[j];
                float v = V[(long)idx * K + f];
                sum_v += v;
                sum_v2 += v * v;
            }
            inter_sum += 0.5f * (sum_v