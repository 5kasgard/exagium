```hypothesis
Family: label-cnn1d (1D CNN with global average pooling). 
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in a 64-sample sequence; a small 1D CNN with ReLU and global pooling captures translation-invariant motifs better than per-position linear weights, while adding only ~2k parameters and ~5k FLOPs/item. 
Failure signal: dev accuracy ≤ label-linear + 0.5% or inference cost > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for 64-byte ordinal sequences.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score → Conv1d(F filters, kernel K, padding) → ReLU → GlobalAvgPool → Linear(2).
Hyperparameters (F,K) chosen on last 20% of train.in (tuning split), then retrained on all train.
Exported weights.bin: magic, d, F, K, mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[2][F], lin_b[2] (all float32)."""
import json, math, struct, sys

import numpy as np

# hyperparameter grid searched on tuning split
GRID = [(8, 3), (8, 5), (16, 3), (16, 5)]
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_fit(X):
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def zscore_apply(X, mu, sd):
    return ((X - mu) / sd).astype(np.float32)


def im2col(x, K, pad):  # x: (N, 64) → (N, 64, K)
    N, L = x.shape
    xp = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    strides = (xp.strides[0], xp.strides[1], xp.strides[1])
    return np.lib.stride_tricks.as_strided(xp, shape=(N, L, K), strides=strides)


def init_params(F, K, rng):
    # conv: (F, K), bias (F,)
    # linear: (2, F), bias (2,)
    scale = math.sqrt(6.0 / K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    scale2 = math.sqrt(6.0 / F)
    lin_w = (rng.uniform(-1, 1, (2, F)) * scale2).astype(np.float32)
    lin_b = np.zeros(2, np.float32)
    return conv_w, conv_b, lin_w, lin_b


def forward(X, conv_w, conv_b, lin_w, lin_b, K, pad):
    # X: (N, 64)
    cols = im2col(X, K, pad)                 # (N, 64, K)
    conv_out = cols @ conv_w.T + conv_b      # (N, 64, F)
    relu_out = np.maximum(conv_out, 0)
    pooled = relu_out.mean(axis=1)           # (N, F)
    scores = pooled @ lin_w.T + lin_b        # (N, 2)
    return scores, pooled, relu_out, cols


def loss_grad(scores, y):
    # softmax cross-entropy gradient
    N = scores.shape[0]
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return (probs / N).astype(np.float32)    # (N, 2)


def backward(dscores, pooled, relu_out, cols, lin_w, K, pad, L2):
    N = dscores.shape[0]
    F = lin_w.shape[1]
    # linear grads
    dlin_w = dscores.T @ pooled + L2 * lin_w
    dlin_b = dscores.sum(axis=0)
    # pooled grad
    dpooled = dscores @ lin_w                # (N, F)
    # global avg pool grad
    drelu = dpooled[:, None, :] / 64.0       # (N, 64, F)
    # ReLU grad
    drelu[relu_out <= 0] = 0.0
    # conv grads
    dconv_w = np.zeros_like(conv_w)
    dconv_b = np.zeros(F, np.float32)
    for f in range(F):
        dconv_w[f] = (cols * drelu[:, :, f:f+1]).sum(axis=(0, 1)) + L2 * conv_w[f]
        dconv_b[f] = drelu[:, :, f].sum()
    return dconv_w, dconv_b, dlin_w, dlin_b


def train_split(X, y, F, K, rng):
    pad = (K - 1) // 2
    conv_w, conv_b, lin_w, lin_b = init_params(F, K, rng)
    # Adam state
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            scores, pooled, relu_out, cols = forward(xb, conv_w, conv_b, lin_w, lin_b, K, pad)
            dscores = loss_grad(scores, yb)
            dconv_w, dconv_b, dlin_w, dlin_b = backward(dscores, pooled, relu_out, cols, lin_w, K, pad, L2)
            grads = [dconv_w, dconv_b, dlin_w, dlin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return conv_w, conv_b, lin_w, lin_b


def accuracy(X, y, conv_w, conv_b, lin_w, lin_b, K):
    pad = (K - 1) // 2
    scores, _, _, _ = forward(X, conv_w, conv_b, lin_w, lin_b, K, pad)
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_n = n // 5  # last 20%
    X_train, X_tune = X[:-tune_n], X[-tune_n:]
    y_train, y_tune = y[:-tune_n], y[-tune_n:]

    # compute normalization on ALL training data (4000)
    mu, sd = zscore_fit(X)
    X_all_n = zscore_apply(X, mu, sd)
    X_train_n = X_all_n[:-tune_n]
    X_tune_n = X_all_n[-tune_n:]

    best_acc = -1.0
    best_params = None
    best_F = best_K = None
    base_rng = np.random.default_rng(SEED)

    for F, K in GRID:
        rng = np.random.default_rng(base_rng.integers(2**32))
        conv_w, conv_b, lin_w, lin_b = train_split(X_train_n, y_train, F, K, rng)
        acc = accuracy(X_tune_n, y_tune, conv_w, conv_b, lin_w, lin_b, K)
        if acc > best_acc:
            best_acc = acc
            best_F, best_K = F, K
            best_params = (conv_w, conv_b, lin_w, lin_b)

    # retrain best on all data
    rng = np.random.default_rng(SEED)
    conv_w, conv_b, lin_w, lin_b = train_split(X_all_n, y, best_F, best_K, rng)

    # write weights.bin
    magic = 0x434E4E31  # 'CNN1'
    pad = (best_K - 1) // 2
    out = struct.pack("<4i", magic, d, best_F, best_K)
    out += mu.tobytes() + sd.tobytes()
    out += best_params[0].astype("<f4").tobytes()  # conv_w
    out += best_params[1].astype("<f4").tobytes()  # conv_b
    out += best_params[2].astype("<f4").tobytes()  # lin_w
    out += best_params[3].astype("<f4").tobytes()  # lin_b
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3];
    if (d != 64 || F <= 0 || K <= 0 || K > 64) { fprintf(stderr, "bad header dims\n"); return 3; }
    int pad = (K - 1) / 2;
    size_t expected = 16
        + 4L * d * 2                     // mean, std
        + 4L * F * K                     // conv_w
        + 4L * F                         // conv_b
        + 4L * 2 * F                     // lin_w
        + 4L * 2;                        // lin_b
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w  = conv_b + F;
    const float *lin_b  = lin_w  + (long)2 * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* normalize */
        for (int j = 0; j < d; j++) {
            float v = xi[j];
            xn[j] = (v - mean[j]) / std[j];
        }
        /* conv1d + ReLU */
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + (long)f * K;
            float b = conv_b[f];
            for (int p = 0; p < d; p++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = p - pad + kk;
                    if (idx >= 0 && idx < d) acc += xn[idx] * w[kk];
                }
                conv_out[(long)p * F + f] = acc > 0.0f ? acc : 0.0f;
            }
        }
        /* global average pooling */
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) sum += conv_out[(long)p * F + f];
            pooled[f] = sum / d;
        }
        /* linear */
        scores[0] = lin_b[0];
        scores[1] = lin_b[1];
        for (int f = 0; f < F; f++) {
            scores[0] += pooled[f] * lin_w[f];
            scores[1] += pooled[f] * lin_w[F + f];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```