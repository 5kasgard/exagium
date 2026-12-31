```hypothesis
Family: label-tconv (tiny 1D CNN). Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear per-position model cannot capture. A 1D conv with ReLU and global pooling learns shift-invariant detectors for these patterns. If dev accuracy does not exceed label-linear, the anomalies may be too subtle for this capacity or require longer-range context.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
F = 8          # number of filters
K = 5          # kernel size (odd)
LR = 1e-3
L2 = 1e-4
BATCH = 32
MAX_EPOCHS = 100
SEED = 1
VAL_FRACTION = 0.2

MAGIC = 0x54434E31  # 'TCN1' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Split: last 20% for validation (tuning split)
    val_size = int(n * VAL_FRACTION)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    # Compute normalization stats on training portion only
    X_train = X[train_idx].astype(np.float32)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0

    def normalize(X_batch):
        return (X_batch.astype(np.float32) - mean) / std

    # Initialize parameters
    # conv_weight: (F, K)
    conv_weight = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_bias = np.zeros(F, np.float32)
    # linear_weight: (F, C)
    linear_weight = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    linear_bias = np.zeros(C, np.float32)

    params = [conv_weight, conv_bias, linear_weight, linear_bias]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Z):
        # Z: (batch, d)
        n_batch = Z.shape[0]
        pad = K // 2
        # conv
        conv_out = np.zeros((n_batch, d, F), np.float32)
        for f in range(F):
            w = conv_weight[f]
            b = conv_bias[f]
            for j in range(d):
                s = 0.0
                for k in range(K):
                    idx = j - pad + k
                    if 0 <= idx < d:
                        s += Z[:, idx] * w[k]
                conv_out[:, j, f] = s + b
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global average pool
        pool = conv_out.mean(axis=1)  # (batch, F)
        # linear
        logits = pool @ linear_weight + linear_bias  # (batch, C)
        return logits, pool, conv_out

    def loss_grad(logits, y_batch):
        # cross-entropy gradient
        n_batch = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(n_batch), y_batch] -= 1.0
        probs /= n_batch
        return probs  # dL/dlogits

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(train_idx))
        for s in range(0, len(train_idx), BATCH):
            idx = train_idx[order[s:s+BATCH]]
            Z = normalize(X[idx])
            yy = y[idx]

            logits, pool, conv_out = forward(Z)
            g_logits = loss_grad(logits, yy)  # (batch, C)

            # gradients
            # linear
            g_linear_weight = pool.T @ g_logits + L2 * linear_weight
            g_linear_bias = g_logits.sum(axis=0)

            # pool gradient
            g_pool = g_logits @ linear_weight.T  # (batch, F)

            # conv_out gradient (after ReLU)
            g_conv_out = g_pool[:, None, :] / d  # (batch, 1, F) broadcast to (batch, d, F)
            g_conv_out = g_conv_out * (conv_out > 0)

            # conv_weight and conv_bias gradients
            g_conv_weight = np.zeros_like(conv_weight)
            g_conv_bias = np.zeros_like(conv_bias)
            pad = K // 2
            for f in range(F):
                g_conv_bias[f] = g_conv_out[:, :, f].sum()
                for k in range(K):
                    idx_in = np.arange(d) - pad + k
                    mask = (idx_in >= 0) & (idx_in < d)
                    if mask.any():
                        valid_j = np.where(mask)[0]
                        idx_valid = idx_in[mask]
                        g_conv_weight[f, k] = np.sum(g_conv_out[np.arange(Z.shape[0])[:, None], valid_j, f] * Z[:, idx_valid])
                g_conv_weight[f] += L2 * conv_weight[f]

            grads = [g_conv_weight, g_conv_bias, g_linear_weight, g_linear_bias]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation
        Z_val = normalize(X[val_idx])
        logits_val, _, _ = forward(Z_val)
        pred = logits_val.argmax(axis=1)
        val_acc = (pred == y[val_idx]).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]

    # Retrain on all data for best_epoch epochs
    if best_params is not None:
        conv_weight, conv_bias, linear_weight, linear_bias = best_params
    else:
        # fallback
        best_epoch = MAX_EPOCHS

    # Recompute stats on all data
    mean_all = X.astype(np.float32).mean(axis=0)
    std_all = X.astype(np.float32).std(axis=0)
    std_all[std_all == 0] = 1.0

    # Train on all data for best_epoch epochs
    params = [conv_weight, conv_bias, linear_weight, linear_bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Z = (X[idx].astype(np.float32) - mean_all) / std_all
            yy = y[idx]

            logits, pool, conv_out = forward(Z)
            g_logits = loss_grad(logits, yy)

            g_linear_weight = pool.T @ g_logits + L2 * linear_weight
            g_linear_bias = g_logits.sum(axis=0)

            g_pool = g_logits @ linear_weight.T
            g_conv_out = g_pool[:, None, :] / d
            g_conv_out = g_conv_out * (conv_out > 0)

            g_conv_weight = np.zeros_like(conv_weight)
            g_conv_bias = np.zeros_like(conv_bias)
            pad = K // 2
            for f in range(F):
                g_conv_bias[f] = g_conv_out[:, :, f].sum()
                for k in range(K):
                    idx_in = np.arange(d) - pad + k
                    mask = (idx_in >= 0) & (idx_in < d)
                    if mask.any():
                        valid_j = np.where(mask)[0]
                        idx_valid = idx_in[mask]
                        g_conv_weight[f, k] = np.sum(g_conv_out[np.arange(Z.shape[0])[:, None], valid_j, f] * Z[:, idx_valid])
                g_conv_weight[f] += L2 * conv_weight[f]

            grads = [g_conv_weight, g_conv_bias, g_linear_weight, g_linear_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    conv_weight, conv_bias, linear_weight, linear_bias = params

    # Write weights.bin
    # Format: magic, d, C, F, K, mean[d], std[d], conv_weight[F][K], conv_bias[F], linear_weight[F][C], linear_bias[C]
    expected_size = 4*5 + 4*(d + d + F*K + F + F*C + C)
    out = struct.pack("<5i", MAGIC, d, C, F, K)
    out += mean_all.astype("<f4").tobytes()
    out += std_all.astype("<f4").tobytes()
    out += conv_weight.astype("<f4").tobytes()
    out += conv_bias.astype("<f4").tobytes()
    out += linear_weight.astype("<f4").tobytes()
    out += linear_bias.astype("<f4").tobytes()
    assert len(out) == expected_size, f"size mismatch {len(out)} vs {expected_size}"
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || d != 64 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t offset = 5 * sizeof(int32_t);
    const float *mean = (const float *)(wb + offset); offset += d * sizeof(float);
    const float *std = (const float *)(wb + offset); offset += d * sizeof(float);
    const float *conv_weight = (const float *)(wb + offset); offset += F * K * sizeof(float);
    const float *conv_bias = (const float *)(wb + offset); offset += F * sizeof(float);
    const float *linear_weight = (const float *)(wb + offset); offset += F * C * sizeof(float);
    const float *linear_bias = (const float *)(wb + offset); offset += C * sizeof(float);
    if (offset != (size_t)nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_weight + f * K;
            float b = conv_bias[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j - pad + kk;
                    if (idx >= 0 && idx < d) {
                        sum += norm[idx] * w[kk];
                    }
                }
                conv_out[j * F + f] = sum > 0 ? sum : 0;
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = linear_bias[c];
            for (int f = 0; f < F; f++) {
                sum += pool[f] * linear_weight[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(norm); free(conv_out); free(pool); free(logits);
    if (x) free(x);
    free(wb);
    return 0;
}
```