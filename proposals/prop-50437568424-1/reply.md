```hypothesis
Family: label-cnn1d — a tiny 1D CNN (4 filters, kernel 3, global max-pool, linear head).  
Why: anomalies are local temporal patterns (spike, step, frequency change) that a linear model on per-sample z-scores cannot capture; a width-3 convolution sees these directly.  
Cost: ~1k multiply-adds/item (comparable to label-linear with a small hidden layer).  
Failure signal: dev accuracy ≤ label-linear + 0.5% → not worth the extra complexity.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(4 filters, kernel=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(2).
Weights: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], conv_w[F*K], conv_b[F], lin_w[C*F], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, BATCH, MAX_EPOCHS, PATIENCE = 1e-3, 64, 100, 10
F, K = 4, 3          # filters, kernel size
VAL_FRAC = 0.2       # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    assert d == 64 and C == 2 and F == 4 and K == 3

    # split: last 20% for validation (tuning split)
    val_sz = int(n * VAL_FRAC)
    trn_sz = n - val_sz
    idx = np.arange(n)
    trn_idx, val_idx = idx[:trn_sz], idx[trn_sz:]
    X_trn, y_trn = X[trn_idx], y[trn_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # per-position z-score on training set
    mu = X_trn.mean(axis=0, dtype=np.float64)
    sd = X_trn.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    mu32 = mu.astype(np.float32)
    sd32 = sd.astype(np.float32)

    def normalize(X_raw):
        return ((X_raw.astype(np.float32) - mu32) / sd32).astype(np.float32)

    Z_trn = normalize(X_trn)
    Z_val = normalize(X_val)

    rng = np.random.default_rng(SEED)
    # init
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    # Adam state
    params = [conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(Z):
        # Z: (B, d)
        B = Z.shape[0]
        # conv: (B, F, d)
        conv_out = np.zeros((B, F, d), np.float32)
        for f in range(F):
            for k in range(K):
                idx = np.arange(d) + k - 1
                valid = (idx >= 0) & (idx < d)
                idx_safe = np.clip(idx, 0, d - 1)
                conv_out[:, f, valid] += Z[:, idx_safe[valid]] * conv_w[f, k]
            conv_out[:, f, :] += conv_b[f]
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.max(axis=2)           # (B, F)
        logits = pool_out @ lin_w.T + lin_b        # (B, C)
        return conv_out, relu_out, pool_out, logits

    def loss_grad(logits, y):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs.astype(np.float32) / B

    def backward(Z, conv_out, relu_out, pool_out, d_logits):
        # d_logits: (B, C)
        B = Z.shape[0]
        # linear grads
        d_lin_w = d_logits.T @ pool_out
        d_lin_b = d_logits.sum(axis=0)
        # pool grad
        d_pool = d_logits @ lin_w                 # (B, F)
        # relu grad: pass through where relu_out > 0
        d_relu = np.zeros_like(relu_out)
        for f in range(F):
            max_pos = relu_out[:, f, :].argmax(axis=1)
            d_relu[np.arange(B), f, max_pos] = d_pool[:, f]
        # conv grad (only where conv_out > 0)
        d_conv = d_relu * (conv_out > 0)
        # conv weight/bias grads
        d_conv_w = np.zeros_like(conv_w)
        d_conv_b = np.zeros_like(conv_b)
        for f in range(F):
            for k in range(K):
                idx = np.arange(d) + k - 1
                valid = (idx >= 0) & (idx < d)
                idx_safe = np.clip(idx, 0, d - 1)
                d_conv_w[f, k] = np.sum(d_conv[:, f, valid] * Z[:, idx_safe[valid]])
            d_conv_b[f] = d_conv[:, f, :].sum()
        # input grad not needed
        return d_conv_w, d_conv_b, d_lin_w, d_lin_b

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(trn_sz)
        for s in range(0, trn_sz, BATCH):
            idx_b = order[s:s + BATCH]
            Z_b = Z_trn[idx_b]
            y_b = y_trn[idx_b]
            conv_out, relu_out, pool_out, logits = forward(Z_b)
            d_logits = loss_grad(logits, y_b)
            grads = backward(Z_b, conv_out, relu_out, pool_out, d_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # validation accuracy
        _, _, pool_val, logits_val = forward(Z_val)
        pred = logits_val.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break

    # retrain on full data for best_epoch+1 epochs
    conv_w, conv_b, lin_w, lin_b = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    Z_all = normalize(X)
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_b = order[s:s + BATCH]
            Z_b = Z_all[idx_b]
            y_b = y[idx_b]
            conv_out, relu_out, pool_out, logits = forward(Z_b)
            d_logits = loss_grad(logits, y_b)
            grads = backward(Z_b, conv_out, relu_out, pool_out, d_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights
    magic = 0x434E4E31  # 'CNN1' little-endian
    conv_w, conv_b, lin_w, lin_b = params
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mu32.tobytes() + sd32.tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434E4E31, int32 d,F,K,C; float32 mean[d], std[d],
 *   conv_w[F*K], conv_b[F], lin_w[C*F], lin_b[C]. All little-endian. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 4 || K != 3 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (2L*d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *lin_w  = conv_b + F;
    const float *lin_b  = lin_w  + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64], conv_out[4][64], relu_out[4][64], pool_out[4], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - mean[j]) / std[j];

        // conv + relu
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;
                    if (idx >= 0 && idx < d) sum += xf[idx] * conv_w[f * K + kk];
                }
                conv_out[f][t] = sum;
                relu_out[f][t] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = relu_out[f][0];
            for (int t = 1; t < d; t++) if (relu_out[f][t] > mx) mx = relu_out[f][t];
            pool_out[f] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * lin_w[c * F + f];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```