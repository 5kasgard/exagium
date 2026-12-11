```hypothesis
Factorization Machine (label-fm): learns a bias, per-feature-value linear weights, and low-rank embeddings (k=8) to capture pairwise interactions via the FM dot-product trick. Adult has many categorical features where interactions matter (e.g., education × occupation), which a linear model misses; FM adds only O(d·256·k) parameters and O(d·k) inference cost. If it does not beat label-linear (0.8524), either interactions are weak or the embedding rank is too small for this quantized representation.
```

```python
"""Factorization Machine for tabular label tasks: bias + linear + pairwise interactions via k-dim embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.
Exported: int32 magic 0x464D31, d, k, C; float32 bias, linear[d*256], emb[d*256*k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
GRID = {
    'k': [4, 8],
    'lr': [0.03, 0.1],
    'l2': [1e-4, 1e-3],
    'epochs': [10, 20],
}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(X, bias, linear, emb, k):
    """X: (n, d) uint8. Returns logits (n,)."""
    n, d = X.shape
    # linear part
    lin = bias + np.sum(linear[X.ravel()].reshape(n, d), axis=1)  # linear is (d*256,)
    # interaction part
    emb_sum = np.zeros((n, k), dtype=np.float32)
    emb_sq_sum = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        e = emb[j * 256 * k:(j + 1) * 256 * k].reshape(256, k)  # (256, k)
        vals = X[:, j]
        emb_sum += e[vals]
        emb_sq_sum += e[vals] ** 2
    inter = 0.5 * np.sum(emb_sum ** 2 - emb_sq_sum, axis=1)
    return lin + inter


def train_fm(X, y, k, lr, l2, epochs, rng):
    n, d = X.shape
    # init
    bias = np.float32(0.0)
    linear = np.zeros(d * 256, dtype=np.float32)
    emb = rng.normal(0, 0.01, size=d * 256 * k).astype(np.float32)
    # Adam state
    m_bias = v_bias = 0.0
    m_lin = np.zeros_like(linear); v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(emb); v_emb = np.zeros_like(emb)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]; yb = y[idx]
            # forward
            n_b = len(yb)
            lin_part = bias + np.sum(linear[xb.ravel()].reshape(n_b, d), axis=1)
            emb_sum = np.zeros((n_b, k), dtype=np.float32)
            emb_sq_sum = np.zeros((n_b, k), dtype=np.float32)
            for j in range(d):
                e = emb[j * 256 * k:(j + 1) * 256 * k].reshape(256, k)
                vals = xb[:, j]
                emb_sum += e[vals]
                emb_sq_sum += e[vals] ** 2
            inter = 0.5 * np.sum(emb_sum ** 2 - emb_sq_sum, axis=1)
            logits = lin_part + inter
            # logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)  # (n_b,)
            # gradients
            g_bias = grad.mean()
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(emb)
            for j in range(d):
                vals = xb[:, j]
                # linear gradient
                np.add.at(g_lin, j * 256 + vals, grad)
                # embedding gradient
                e = emb[j * 256 * k:(j + 1) * 256 * k].reshape(256, k)
                # d(inter)/d e_{j,v,f} = grad_i * (emb_sum_{i,f} - e_{j,v,f})
                # we accumulate per feature-value
                for f in range(k):
                    diff = emb_sum[:, f] - e[vals, f]
                    np.add.at(g_emb, j * 256 * k + vals * k + f, grad * diff)
            g_lin /= n_b
            g_emb /= n_b
            # L2 regularization
            g_lin += l2 * linear
            g_emb += l2 * emb
            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            bias -= lr * (m_bias / (1 - 0.9 ** t)) / (math.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            linear -= lr * (m_lin / (1 - 0.9 ** t)) / (np.sqrt(v_lin / (1 - 0.999 ** t)) + 1e-8)
            # emb
            m_emb = 0.9 * m_emb + 0.1 * g_emb
            v_emb = 0.999 * v_emb + 0.001 * g_emb * g_emb
            emb -= lr * (m_emb / (1 - 0.9 ** t)) / (np.sqrt(v_emb / (1 - 0.999 ** t)) + 1e-8)
    return bias, linear, emb


def evaluate(X, y, bias, linear, emb, k):
    logits = fm_forward(X, bias, linear, emb, k)
    pred = (logits > 0).astype(np.int64)
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    # split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_model = None

    for k in GRID['k']:
        for lr in GRID['lr']:
            for l2 in GRID['l2']:
                for epochs in GRID['epochs']:
                    # train on tuning train split
                    model = train_fm(X_tr, y_tr, k, lr, l2, epochs, rng)
                    acc = evaluate(X_val, y_val, *model, k)
                    if acc > best_acc:
                        best_acc = acc
                        best_params = (k, lr, l2, epochs)
                        best_model = model

    # retrain on all data with best hyperparameters
    k, lr, l2, epochs = best_params
    rng = np.random.default_rng(SEED)  # reset for deterministic final train
    bias, linear, emb = train_fm(X, y, k, lr, l2, epochs, rng)

    # write weights
    out = struct.pack("<4i", 0x464D31, d, k, C)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k <= 0 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = calloc(k, sizeof(float));
    float *emb_sq_sum = calloc(k, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = bias;
        memset(emb_sum, 0, k * sizeof(float));
        memset(emb_sq_sum, 0, k * sizeof(float));
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float val = e[f];
                emb_sum[f] += val;
                emb_sq_sum[f] += val * val;
            }
        }
        for (int f = 0; f < k; f++) logit += 0.5f * (emb_sum[f] * emb_sum[f] - emb_sq_sum[f]);
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```