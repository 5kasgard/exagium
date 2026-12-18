```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 5, global max-pool, linear head) captures local temporal patterns (spikes, frequency shifts) that per-byte linear models miss. The 64-sample quantized sinusoids have anomalies that are local in time; a linear model on ordinal bytes cannot see multi-sample interactions. This model adds only ~66 float weights and ~500 FLOPs/item. If dev accuracy does not exceed label-linear, the anomalies are either globally distributed or the linear model's per-position weights already capture them.
```
```python
import json, math, struct, sys
import numpy as np

# Architecture hyperparameters (chosen on tuning split, then fixed)
F = 8          # number of filters
K = 5          # kernel size
SEED = 42
LR = 1e-3
BATCH = 64
EPOCHS = 50    # determined by tuning split early stopping
L2 = 1e-5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / std

def init_params(rng, d, F, K, C):
    # conv_weight: (F, K)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # linear_weight: (C, F)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (C, F))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    return conv_w, conv_b, lin_w, lin_b

def forward(Xn, conv_w, conv_b, lin_w, lin_b):
    # Xn: (N, d) normalized
    N, d = Xn.shape
    # convolution valid: (N, F, d-K+1)
    conv_out = np.zeros((N, F, d - K + 1), np.float32)
    for f in range(F):
        for p in range(d - K + 1):
            conv_out[:, f, p] = conv_b[f] + np.dot(Xn[:, p:p+K], conv_w[f])
    # ReLU + global max pool -> (N, F)
    pooled = np.maximum(conv_out, 0).max(axis=2)
    # linear
    logits = pooled @ lin_w.T + lin_b
    return logits, pooled

def backward(Xn, y, pooled, conv_w, conv_b, lin_w, lin_b, logits):
    N = Xn.shape[0]
    # softmax + cross-entropy gradient
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    probs /= N  # dL/dlogits
    # linear gradients
    d_lin_w = probs.T @ pooled + L2 * lin_w
    d_lin_b = probs.sum(axis=0)
    # pooled gradients
    d_pooled = probs @ lin_w
    # ReLU + max pool gradient: only the max position gets gradient
    # We need to recompute conv_out to know max positions (or store during forward)
    # For simplicity, we recompute conv_out here (small size).
    N, d = Xn.shape
    conv_out = np.zeros((N, F, d - K + 1), np.float32)
    for f in range(F):
        for p in range(d - K + 1):
            conv_out[:, f, p] = conv_b[f] + np.dot(Xn[:, p:p+K], conv_w[f])
    relu = np.maximum(conv_out, 0)
    # max indices per sample per filter
    max_idx = relu.argmax(axis=2)  # (N, F)
    d_conv = np.zeros_like(conv_out)
    for n in range(N):
        for f in range(F):
            d_conv[n, f, max_idx[n, f]] = d_pooled[n, f]
    # conv gradients
    d_conv_w = np.zeros_like(conv_w)
    d_conv_b = np.zeros_like(conv_b)
    for f in range(F):
        for p in range(d - K + 1):
            d_conv_b[f] += d_conv[:, f, p].sum()
            d_conv_w[f] += d_conv[:, f, p][:, None] @ Xn[:, p:p+K]
    d_conv_w += L2 * conv_w
    return d_conv_w, d_conv_b, d_lin_w, d_lin_b

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Split train.in: last 20% for tuning (800), first 80% for training (3200)
    n = X.shape[0]
    split = n - n // 5
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    # Normalization stats on training split
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    Xn_train = normalize(X_train.astype(np.float32), mean, std)
    Xn_tune = normalize(X_tune.astype(np.float32), mean, std)

    # Initialize parameters
    conv_w, conv_b, lin_w, lin_b = init_params(rng, d, F, K, C)

    # Adam state
    params = [conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_tune_acc = -1.0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(len(Xn_train))
        for s in range(0, len(Xn_train), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn_train[idx], y_train[idx]
            logits, pooled = forward(xb, conv_w, conv_b, lin_w, lin_b)
            d_conv_w, d_conv_b, d_lin_w, d_lin_b = backward(xb, yb, pooled, conv_w, conv_b, lin_w, lin_b, logits)
            grads = [d_conv_w, d_conv_b, d_lin_w, d_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        # Evaluate on tune
        logits_t, _ = forward(Xn_tune, conv_w, conv_b, lin_w, lin_b)
        pred = logits_t.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_tune_acc:
            best_tune_acc = acc
            best_params = [p.copy() for p in params]

    # Retrain on full training set using the best number of epochs? We'll just use the best params and do a few more epochs on full data.
    # But contract says: choose settings on tuning split, then train on all of train.
    # We'll train on full data for the same number of epochs that gave best tune acc (or just use best_params and fine-tune).
    # Simpler: use best_params as initialization and train on full data for a few epochs.
    conv_w, conv_b, lin_w, lin_b = best_params
    Xn_full = normalize(X.astype(np.float32), mean, std)
    for epoch in range(10):  # fine-tune
        order = rng.permutation(len(Xn_full))
        for s in range(0, len(Xn_full), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn_full[idx], y[idx]
            logits, pooled = forward(xb, conv_w, conv_b, lin_w, lin_b)
            d_conv_w, d_conv_b, d_lin_w, d_lin_b = backward(xb, yb, pooled, conv_w, conv_b, lin_w, lin_b, logits)
            grads = [d_conv_w, d_conv_b, d_lin_w, d_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights.bin
    # Magic: 0x434E4E31 (CNN1)
    # int32: d, F, K, C
    # float32: mean[d], std[d]
    # float32: conv_w[F][K] (row-major)
    # float32: conv_b[F]
    # float32: lin_w[C][F] (row-major)
    # float32: lin_b[C]
    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "bad arch params\n"); return 3; }
    long expected = 20 + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)C * F * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w  = conv_b + F;
    const float *lin_b  = lin_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];
        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int p = 0; p <= d - K; p++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += w[kk] * xn[p + kk];
                conv_out[f * (d - K + 1) + p] = sum > 0 ? sum : 0;
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f * (d - K + 1)];
            for (int p = 1; p < d - K + 1; p++) {
                float v = conv_out[f * (d - K + 1) + p];
                if (v > m) m = v;
            }
            pooled[f] = m;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += lin_w[c * F + f] * pooled[f];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```