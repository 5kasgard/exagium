```hypothesis
Family: label-cnn1d (1D CNN with global max pooling).  
Why: Anomalies are local temporal perturbations (spike, level shift, frequency change) in a 64‑sample sinusoid. A small 1D convolution (kernel 5, 16 filters) followed by ReLU and global max pooling can detect these patterns better than a per‑position linear model. The model is tiny (~1 KB weights) and inference is a few hundred FLOPs per window.  
Failure signal: If dev accuracy does not exceed label‑linear by ≥1 % the added complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte windows.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-position z-score -> Conv1D(K=5, F=16) -> ReLU -> GlobalMaxPool -> Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, max_epochs=100, early stopping on 20% validation split.
Weights format (little-endian):
  int32 magic=0x434E4E31, d=64, K=5, F=16, C=2
  float32 mean[d], std[d]
  float32 conv_W[F*K], conv_b[F], fc_W[C*F], fc_b[C]"""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 5          # kernel size
F = 16         # number of filters
VAL_RATIO = 0.2  # last 20% for validation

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

def init_params(rng, d, K, F, C):
    # He init for conv, Xavier for fc
    conv_W = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_W = (rng.normal(0, math.sqrt(2.0 / F), (C, F))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    return conv_W, conv_b, fc_W, fc_b

def forward(Z, conv_W, conv_b, fc_W, fc_b):
    """Z: (B, d) normalized. Returns logits (B, C), and cache for backward."""
    B, d = Z.shape
    T = d - K + 1
    # Convolution + ReLU
    conv_out = np.zeros((B, F, T), np.float32)
    for f in range(F):
        for t in range(T):
            conv_out[:, f, t] = Z[:, t:t+K] @ conv_W[f] + conv_b[f]
    np.maximum(conv_out, 0, out=conv_out)  # ReLU in-place
    # Global max pooling
    pool_out = conv_out.max(axis=2)        # (B, F)
    pool_argmax = conv_out.argmax(axis=2)  # (B, F)
    # Linear
    logits = pool_out @ fc_W.T + fc_b      # (B, C)
    return logits, (Z, conv_out, pool_out, pool_argmax)

def loss_grad(logits, y):
    """Cross-entropy gradient w.r.t logits."""
    B = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B  # (B, C)

def backward(dlogits, cache, conv_W, fc_W, fc_b, y):
    Z, conv_out, pool_out, pool_argmax = cache
    B, d = Z.shape
    T = d - K + 1
    C = fc_W.shape[0]
    # Gradients for fc
    dfc_W = dlogits.T @ pool_out
    dfc_b = dlogits.sum(axis=0)
    # Gradient wrt pooled output
    dpool = dlogits @ fc_W  # (B, F)
    # Gradient through max pooling
    dconv_out = np.zeros_like(conv_out)
    for b in range(B):
        for f in range(F):
            t = pool_argmax[b, f]
            dconv_out[b, f, t] = dpool[b, f]
    # Gradient through ReLU
    dconv_out[conv_out <= 0] = 0
    # Gradients for conv
    dconv_W = np.zeros_like(conv_W)
    dconv_b = np.zeros_like(conv_b)
    for f in range(F):
        for t in range(T):
            dconv_W[f] += (dconv_out[:, f, t][:, None] * Z[:, t:t+K]).sum(axis=0)
        dconv_b[f] = dconv_out[:, f, :].sum()
    # L2 regularization gradients
    dconv_W += L2 * conv_W
    dfc_W += L2 * fc_W
    return dconv_W, dconv_b, dfc_W, dfc_b

def train_loop(X, y, epochs, rng):
    n, d = X.shape
    C = 2
    conv_W, conv_b, fc_W, fc_b = init_params(rng, d, K, F, C)
    # Adam state
    params = [conv_W, conv_b, fc_W, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Z, yy = X[idx], y[idx]
            logits, cache = forward(Z, conv_W, conv_b, fc_W, fc_b)
            dlogits = loss_grad(logits, yy)
            dconv_W, dconv_b, dfc_W, dfc_b = backward(dlogits, cache, conv_W, fc_W, fc_b, yy)
            grads = [dconv_W, dconv_b, dfc_W, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return conv_W, conv_b, fc_W, fc_b

def evaluate(X, y, conv_W, conv_b, fc_W, fc_b):
    logits, _ = forward(X, conv_W, conv_b, fc_W, fc_b)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_all)

    # Split: last 20% validation
    val_size = int(n * VAL_RATIO)
    train_size = n - val_size
    X_train, X_val = X_all[:train_size], X_all[train_size:]
    y_train, y_val = y_all[:train_size], y_all[train_size:]

    # Normalization on training split
    mu, sd = zscore_fit(X_train)
    X_train_n = zscore_apply(X_train, mu, sd)
    X_val_n = zscore_apply(X_val, mu, sd)

    rng = np.random.default_rng(SEED)
    # Train with early stopping on validation
    best_acc = -1
    best_epoch = 0
    best_params = None
    # We'll train incrementally and validate each epoch
    conv_W, conv_b, fc_W, fc_b = init_params(rng, d, K, F, C)
    params = [conv_W, conv_b, fc_W, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s+BATCH]
            Z, yy = X_train_n[idx], y_train[idx]
            logits, cache = forward(Z, conv_W, conv_b, fc_W, fc_b)
            dlogits = loss_grad(logits, yy)
            dconv_W, dconv_b, dfc_W, dfc_b = backward(dlogits, cache, conv_W, fc_W, fc_b, yy)
            grads = [dconv_W, dconv_b, dfc_W, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validate
        val_acc = evaluate(X_val_n, y_val, conv_W, conv_b, fc_W, fc_b)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]

    # Retrain on full data for best_epoch epochs
    mu_full, sd_full = zscore_fit(X_all)
    X_full_n = zscore_apply(X_all, mu_full, sd_full)
    rng = np.random.default_rng(SEED)  # reset seed
    conv_W, conv_b, fc_W, fc_b = init_params(rng, d, K, F, C)
    params = [conv_W, conv_b, fc_W, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Z, yy = X_full_n[idx], y_all[idx]
            logits, cache = forward(Z, conv_W, conv_b, fc_W, fc_b)
            dlogits = loss_grad(logits, yy)
            dconv_W, dconv_b, dfc_W, dfc_b = backward(dlogits, cache, conv_W, fc_W, fc_b, yy)
            grads = [dconv_W, dconv_b, dfc_W, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    MAGIC = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", MAGIC, d, K, F, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        conv_W.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_W.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 16 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (2L*d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *conv_W = p; p += F*K;
    const float *conv_b = p; p += F;
    const float *fc_W   = p; p += C*F;
    const float *fc_b   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *conv_out = malloc(F * (d - K + 1) * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];
        // Convolution + ReLU
        int T = d - K + 1;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < T; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) sum += z[t+kk] * conv_W[f*K + kk];
                conv_out[f*T + t] = sum > 0 ? sum : 0;
            }
        }
        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f*T];
            for (int t = 1; t < T; t++) if (conv_out[f*T + t] > mx) mx = conv_out[f*T + t];
            pool_out[f] = mx;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_W[c*F + f];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```