```hypothesis
We propose a Factorization Machine (FM) with binary output. FM captures pairwise feature interactions via low-rank latent vectors, which should improve accuracy over linear models on tabular data with mixed categorical/numeric features. The model is fast at inference (O(d*k) per item) and has few parameters. We tune latent dimension k on the tuning split. If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-linear (719 Ir/item), the hypothesis fails.
```
```python
import json, math, struct, sys, os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np

# hyperparameters to tune: k (latent dimension)
K_CHOICES = [4, 8, 16, 32]
SEED = 1
LR = 0.01
L2_W = 1e-4
L2_V = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_fm(X, y, k, epochs, rng, w0=0.0, w=None, V=None):
    n, d = X.shape
    feature_count = d * 256
    if w is None:
        w = np.zeros(feature_count, np.float32)
    if V is None:
        V = (rng.normal(0, 0.01, (feature_count, k))).astype(np.float32)
    # Adam state
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_w0, v_w0 = 0.0, 0.0
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = len(idx)
            # feature indices for each example: (b, d)
            feat_idx = (np.arange(d, dtype=np.int32) * 256 + xb).astype(np.int32)
            # linear part
            linear = w0 + w[feat_idx].sum(axis=1)  # (b,)
            # interaction part
            V_batch = V[feat_idx]                  # (b, d, k)
            sum_V = V_batch.sum(axis=1)            # (b, k)
            sum_V_sq = (V_batch ** 2).sum(axis=1)  # (b, k)
            interaction = 0.5 * ((sum_V ** 2 - sum_V_sq).sum(axis=1))  # (b,)
            score = linear + interaction
            p = 1.0 / (1.0 + np.exp(-score))
            grad_score = p - yb                    # (b,)
            # gradients
            g_w0 = grad_score.mean()
            # w gradient
            g_w = np.zeros_like(w)
            np.add.at(g_w, feat_idx.ravel(), np.repeat(grad_score, d))
            g_w += L2_W * w
            # V gradient
            g_V = np.zeros_like(V)
            # diff = sum_V[:, None, :] - V_batch   # (b, d, k)
            diff = sum_V[:, np.newaxis, :] - V_batch
            grad_V_contrib = grad_score[:, np.newaxis, np.newaxis] * diff  # (b, d, k)
            np.add.at(g_V, feat_idx.ravel(), grad_V_contrib.reshape(-1, k))
            g_V += L2_V * V
            # Adam update
            t += 1
            # w0
            m_w0 = 0.9 * m_w0 + 0.1 * g_w0
            v_w0 = 0.999 * v_w0 + 0.001 * g_w0 * g_w0
            w0 -= LR * (m_w0 / (1 - 0.9 ** t)) / (np.sqrt(v_w0 / (1 - 0.999 ** t)) + 1e-8)
            # w
            m_w = 0.9 * m_w + 0.1 * g_w
            v_w = 0.999 * v_w + 0.001 * g_w * g_w
            w -= LR * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8)
            # V
            m_V = 0.9 * m_V + 0.1 * g_V
            v_V = 0.999 * v_V + 0.001 * g_V * g_V
            V -= LR * (m_V / (1 - 0.9 ** t)) / (np.sqrt(v_V / (1 - 0.999 ** t)) + 1e-8)
    return w0, w, V

def eval_fm(X, y, w0, w, V):
    n, d = X.shape
    feat_idx = (np.arange(d, dtype=np.int32) * 256 + X).astype(np.int32)
    linear = w0 + w[feat_idx].sum(axis=1)
    V_batch = V[feat_idx]
    sum_V = V_batch.sum(axis=1)
    sum_V_sq = (V_batch ** 2).sum(axis=1)
    interaction = 0.5 * ((sum_V ** 2 - sum_V_sq).sum(axis=1))
    score = linear + interaction
    pred = (score > 0).astype(np.int64)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    # tuning split: last 20%
    split = n - n // 5
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_k = K_CHOICES[0]
    best_acc = -1.0
    # quick tuning with fewer epochs
    tune_epochs = min(20, math.ceil(SAMPLES / len(X_train)))
    for k in K_CHOICES:
        w0, w, V = train_fm(X_train, y_train, k, tune_epochs, rng)
        acc = eval_fm(X_val, y_val, w0, w, V)
        if acc > best_acc:
            best_acc = acc
            best_k = k
    # final training on all data
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    w0, w, V = train_fm(X, y, best_k, epochs, rng)
    # write weights
    feature_count = d * 256
    magic = 0x464D424C  # "LBFM"
    out = struct.pack("<4I", magic, d, best_k, feature_count)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (binary) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class index (0 or 1). */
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
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x464D424C) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], k = hd[2], feature_count = hd[3];
    if (d != 14 || feature_count != d * 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)feature_count * 4 + (size_t)feature_count * k * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *w0 = (const float *)(hd + 4);
    const float *w = w0 + 1;
    const float *V = w + feature_count;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * k);
    float *sum_V_sq = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = *w0;
        for (int j = 0; j < k; j++) { sum_V[j] = 0.0f; sum_V_sq[j] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            score += w[idx];
            const float *v = V + (size_t)idx * k;
            for (int u = 0; u < k; u++) {
                float vu = v[u];
                sum_V[u] += vu;
                sum_V_sq[u] += vu * vu;
            }
        }
        float interaction = 0.0f;
        for (int u = 0; u < k; u++) {
            interaction += sum_V[u] * sum_V[u] - sum_V_sq[u];
        }
        score += 0.5f * interaction;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```