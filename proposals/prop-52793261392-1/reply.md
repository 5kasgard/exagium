```hypothesis
We propose a tiny 1D CNN (family `label-cnn1d`) with a few filters (e.g., 16) of size 3–5 to capture local temporal patterns (spikes, level shifts, frequency changes) that per-byte logistic regression misses. The model uses valid convolution, ReLU, global max-pooling, and a linear output layer. It is trained with Adam on z-scored inputs; hyperparameters (filter count, kernel size) are chosen on the last 20% tuning split. If dev accuracy does not exceed the linear baseline by at least 0.5%, the approach fails to justify its extra complexity.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_model(X, y, mean, inv_std, F, K, C, epochs, rng):
    d = X.shape[1]
    L = d - K + 1
    X_norm = (X.astype(np.float32) - mean) * inv_std

    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_fc = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    n = X_norm.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]
            yy = y[idx]
            B = len(idx)

            # Forward conv
            conv_out = np.zeros((B, F, L), np.float32)
            for f in range(F):
                wf = W_conv[f]
                for k in range(K):
                    conv_out[:, f, :] += x[:, k:k + L] * wf[k]
            conv_out += b_conv.reshape(1, F, 1)
            # ReLU
            np.maximum(conv_out, 0, out=conv_out)
            # Global max pooling
            pooled = conv_out.max(axis=2)
            # FC
            logits = pooled @ W_fc + b_fc

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B

            # Backprop
            grad_W_fc = pooled.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_fc.T
            grad_conv = grad_pooled[:, :, None] * (conv_out > 0)
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = grad_conv.sum(axis=(0, 2))
            for f in range(F):
                for k in range(K):
                    grad_W_conv[f, k] = (grad_conv[:, f, :] * x[:, k:k + L]).sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    return params


def evaluate(X, y, mean, inv_std, params, F, K, C):
    d = X.shape[1]
    L = d - K + 1
    X_norm = (X.astype(np.float32) - mean) * inv_std
    W_conv, b_conv, W_fc, b_fc = params
    conv_out = np.zeros((X_norm.shape[0], F, L), np.float32)
    for f in range(F):
        wf = W_conv[f]
        for k in range(K):
            conv_out[:, f, :] += X_norm[:, k:k + L] * wf[k]
    conv_out += b_conv.reshape(1, F, 1)
    np.maximum(conv_out, 0, out=conv_out)
    pooled = conv_out.max(axis=2)
    logits = pooled @ W_fc + b_fc
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X_all.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2

    n_all = X_all.shape[0]
    split = int(0.8 * n_all)
    X_train, X_tune = X_all[:split], X_all[split:]
    y_train, y_tune = y_all[:split], y_all[split:]

    # Hyperparameter search on tuning split
    best_acc = -1.0
    best_params = None
    best_hyper = None
    for F in (8, 16):
        for K in (3, 5):
            rng = np.random.default_rng(SEED)
            mean = X_train.mean(axis=0).astype(np.float32)
            std = X_train.std(axis=0).astype(np.float32)
            std[std == 0] = 1.0
            inv_std = 1.0 / std
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / X_train.shape[0]))
            params = train_model(X_train, y_train, mean, inv_std, F, K, C, epochs, rng)
            acc = evaluate(X_tune, y_tune, mean, inv_std, params, F, K, C)
            if acc > best_acc:
                best_acc = acc
                best_hyper = (F, K)
                best_params = params

    # Retrain on all data with best hyperparameters
    F, K = best_hyper
    rng = np.random.default_rng(SEED)
    mean_all = X_all.mean(axis=0).astype(np.float32)
    std_all = X_all.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    inv_std_all = 1.0 / std_all
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_all))
    final_params = train_model(X_all, y_all, mean_all, inv_std_all, F, K, C, epochs, rng)

    # Save weights: magic, d, F, K, C, mean[d], inv_std[d], W_conv[F*K], b_conv[F], W_fc[F*C], b_fc[C]
    W_conv, b_conv, W_fc, b_fc = final_params
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean_all.astype("<f4").tobytes()
    out += inv_std_all.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || d != 64 || K < 1 || K > d || F < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int L = d - K + 1;
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *inv_std = mean + d;
    const float *W_conv = inv_std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * L);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) * inv_std[j];
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float *out_f = conv_out + f * L;
            for (int l = 0; l < L; l++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) sum += norm[l + kk] * wf[kk];
                out_f[l] = sum > 0 ? sum : 0;
            }
        }
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f * L];
            for (int l = 1; l < L; l++) {
                float v = conv_out[f * L + l];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_fc[f * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```