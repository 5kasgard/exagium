```hypothesis
Family: label-fm (Factorization Machine with factorized pairwise interactions).
Why: Adult income depends on feature crosses (e.g., education × occupation, marital-status × relationship). FM adds a low-rank interaction term (rank k=4–16) to a linear model, capturing these crosses with O(d·k) parameters and inference cost, far cheaper than GBDT or MLP while strictly generalizing linear.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2000 Ir/item without meaningful accuracy gain.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread.
Encoding: each feature-value (14 features, 256 values) gets linear weight and k-dim embedding.
Binary classification: score = w0 + sum w_i + 0.5*(||sum v_i||^2 - sum ||v_i||^2)
Hyperparameters chosen on last 20% tuning split, then retrained on all data.
Exported: magic 0x464D4C31, d, k, C=2, w0, w_lin[d*256], V[d*256*k] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
GRID = [
    {'k': 4, 'lr': 1e-3, 'l2': 1e-4, 'epochs': 20},
    {'k': 4, 'lr': 3e-3, 'l2': 1e-4, 'epochs': 20},
    {'k': 8, 'lr': 1e-3, 'l2': 1e-4, 'epochs': 15},
    {'k': 8, 'lr': 3e-3, 'l2': 1e-4, 'epochs': 15},
    {'k': 16, 'lr': 1e-3, 'l2': 1e-4, 'epochs': 10},
    {'k': 16, 'lr': 3e-3, 'l2': 1e-4, 'epochs': 10},
]
BATCH = 256


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def predict_scores(X, w0, w_lin, V, k):
    n, d = X.shape
    scores = np.full(n, w0, dtype=np.float32)
    for j in range(d):
        scores += w_lin[j * 256 + X[:, j]]
    emb_sum = np.zeros((n, k), dtype=np.float32)
    norm_sum = np.zeros(n, dtype=np.float32)
    for j in range(d):
        vals = X[:, j]
        Vj = V[j * 256:(j + 1) * 256]
        emb_sum += Vj[vals]
        norm_sum += np.sum(Vj[vals] ** 2, axis=1)
    emb_dot = np.sum(emb_sum ** 2, axis=1)
    fm = 0.5 * (emb_dot - norm_sum)
    scores += fm
    return scores


def train_fm(X, y, config, rng):
    n, d = X.shape
    k = config['k']
    lr = config['lr']
    l2 = config['l2']
    epochs = config['epochs']

    w0 = 0.0
    w_lin = np.zeros(d * 256, dtype=np.float32)
    V = rng.normal(0, 0.01, (d * 256, k)).astype(np.float32)

    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w_lin)
    v_w = np.zeros_like(w_lin)
    m_V = np.zeros_like(V)
    v_V = np.zeros_like(V)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]
            yb = y[idx]
            bs = len(idx)

            scores = np.full(bs, w0, dtype=np.float32)
            emb_sum = np.zeros((bs, k), dtype=np.float32)
            norm_sum = np.zeros(bs, dtype=np.float32)

            for j in range(d):
                vals = Xb[:, j]
                scores += w_lin[j * 256 + vals]
                Vj = V[j * 256:(j + 1) * 256]
                emb_sum += Vj[vals]
                norm_sum += np.sum(Vj[vals] ** 2, axis=1)

            emb_dot = np.sum(emb_sum ** 2, axis=1)
            fm = 0.5 * (emb_dot - norm_sum)
            scores += fm

            p = sigmoid(scores)
            grad = (p - yb).astype(np.float32)

            gw0 = grad.mean()
            gw = np.zeros_like(w_lin)
            for j in range(d):
                vals = Xb[:, j]
                np.add.at(gw, j * 256 + vals, grad)
            gw /= bs

            gV = np.zeros_like(V)
            for j in range(d):
                vals = Xb[:, j]
                Vj = V[j * 256:(j + 1) * 256]
                diff = emb_sum - Vj[vals]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        gV[j * 256 + v] = (grad[mask][:, None] * diff[mask]).sum(axis=0)
            gV /= bs

            gw += l2 * w_lin
            gV += l2 * V

            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= lr * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w_lin -= lr * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= lr * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    return w0, w_lin, V


def evaluate(X, y, w0, w_lin, V, k):
    scores = predict_scores(X, w0, w_lin, V, k)
    preds = (scores > 0).astype(np.int64)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 14
    C = card["classes"]
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = len(X)
    n_tune = n // 5
    n_train = n - n_tune

    X_train, X_tune = X[:n_train], X[n_train:]
    y_train, y_tune = y[:n_train], y[n_train:]

    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_config = None

    for config in GRID:
        w0, w_lin, V = train_fm(X_train, y_train, config, rng)
        acc = evaluate(X_tune, y_tune, w0, w_lin, V, config['k'])
        if acc > best_acc:
            best_acc = acc
            best_config = config

    rng_full = np.random.default_rng(SEED)
    w0, w_lin, V = train_fm(X, y, best_config, rng_full)

    k = best_config['k']
    header = struct.pack("<4i", 0x464D4C31, d, k, C)
    w0_bytes = np.array([w0], dtype=np.float32).astype("<f4").tobytes()
    w_lin_bytes = w_lin.astype("<f4").tobytes()
    V_bytes = V.astype("<f4").tobytes()

    out = header + w0_bytes + w_lin_bytes + V_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine for binary label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (0 or 1).
 * Weights format: magic 0x464D4C31, int32 d, int32 k, int32 C(=2),
 *   float32 w0, float32 w_lin[d*256], float32 V[d*256*k] (all little-endian).
 * Score = w0 + sum_j w_lin[j*256 + x_j] + 0.5*(||sum_j V_j||^2 - sum_j ||V_j||^2)
 * Predict 1 if score > 0 else 0. */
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
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k <= 0 || k > 64) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(wb + 16);
    float w0 = ptr[0];
    float *w_lin = ptr + 1;
    float *V = w_lin + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float score = w0;
        for (int f = 0; f < k; f++) emb_sum[f] = 0.0f;
        float norm_sum = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            int idx = j * 256 + v;
            score += w_lin[idx];
            float *Vi = V + (long)idx * k;
            float vnorm = 0.0f;
            for (int f = 0; f < k; f++) {
                float val = Vi[f];
                emb_sum[f] += val;
                vnorm += val * val;
            }
            norm_sum += vnorm;
        }

        float emb_dot = 0.0f;
        for (int f = 0; f < k; f++) emb_dot += emb_sum[f] * emb_sum[f];
        float fm = 0.5f * (emb_dot - norm_sum);
        score += fm;

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    return 0;
}
```