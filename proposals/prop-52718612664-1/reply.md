```hypothesis
Family: label-cnn1d. A tiny 1D convolutional network (8 filters, kernel 3, padding 1) with per-position input normalization, ReLU, global max pooling, and a linear head. The anomalies (spikes, level shifts, frequency changes) are local temporal patterns that convolutions capture better than per-position linear models. The model has ~50 parameters, so it trains fast and infers with ~2k FLOPs/item. If dev accuracy does not beat label-linear by >1% or inference cost exceeds label-linear, the approach fails.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(1,8,k=3,pad=1) -> ReLU -> GlobalMaxPool -> Linear(8,2).
Exported weights: magic, d, C, K, F, mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[C][F], lin_b[C] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 5
VAL_FRAC = 0.2  # last 20% for tuning
KERNEL = 3
FILTERS = 8
EPS = 1e-6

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
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split: last 20% for validation (tuning)
    val_size = int(n * VAL_FRAC)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # Per-position normalization statistics on training split only
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std < EPS] = 1.0

    def normalize(X_raw):
        return ((X_raw.astype(np.float32) - mean) / std).astype(np.float32)

    X_train_n = normalize(X_train)
    X_val_n = normalize(X_val)

    # Model parameters
    rng = np.random.default_rng(SEED)
    # Conv: [F, K]
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL))).astype(np.float32)
    conv_b = np.zeros(FILTERS, dtype=np.float32)
    # Linear: [C, F]
    lin_w = (rng.normal(0, math.sqrt(2.0 / FILTERS), (C, FILTERS))).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2 = 0.9, 0.999

    def forward(X_batch):
        # X_batch: [B, d]
        B = X_batch.shape[0]
        # Conv with padding=1
        conv_out = np.zeros((B, FILTERS, d), dtype=np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                idx = k - 1  # -1,0,1
                if idx == -1:
                    conv_out[:, f, 1:] += X_batch[:, :-1, None].squeeze(-1) * conv_w[f, k]
                elif idx == 0:
                    conv_out[:, f, :] += X_batch * conv_w[f, k]
                else:  # idx == 1
                    conv_out[:, f, :-1] += X_batch[:, 1:] * conv_w[f, k]
            conv_out[:, f, :] += conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pool
        pooled = conv_out.max(axis=2)  # [B, F]
        # Linear
        logits = pooled @ lin_w.T + lin_b  # [B, C]
        return logits, pooled, conv_out

    def loss_grad(logits, y_batch):
        # Softmax cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        probs /= B
        return probs.astype(np.float32)  # dL/dlogits

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    wait = 0

    for epoch in range(MAX_EPOCHS):
        # Shuffle training data
        perm = rng.permutation(len(X_train_n))
        for s in range(0, len(X_train_n), BATCH):
            idx = perm[s:s+BATCH]
            xb, yb = X_train_n[idx], y_train[idx]
            logits, pooled, conv_out = forward(xb)
            g_logits = loss_grad(logits, yb)  # [B, C]

            # Linear grads
            g_lin_w = g_logits.T @ pooled  # [C, F]
            g_lin_b = g_logits.sum(axis=0)  # [C]

            # Backprop through pooling: max pool gradient routes to argmax positions
            g_pooled = g_logits @ lin_w  # [B, F]
            g_conv_out = np.zeros_like(conv_out)
            for b in range(BATCH):
                for f in range(FILTERS):
                    max_pos = np.argmax(conv_out[b, f])
                    g_conv_out[b, f, max_pos] = g_pooled[b, f]

            # ReLU grad
            g_conv_out[conv_out <= 0] = 0.0

            # Conv grads
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    idx_k = k - 1
                    if idx_k == -1:
                        g_conv_w[f, k] = np.sum(g_conv_out[:, f, 1:] * xb[:, :-1])
                    elif idx_k == 0:
                        g_conv_w[f, k] = np.sum(g_conv_out[:, f, :] * xb)
                    else:
                        g_conv_w[f, k] = np.sum(g_conv_out[:, f, :-1] * xb[:, 1:])
                g_conv_b[f] = g_conv_out[:, f, :].sum()

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation accuracy
        val_logits, _, _ = forward(X_val_n)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # Retrain on all data for best_epoch+1 epochs
    X_all_n = normalize(X)
    # Re-initialize with same seed for reproducibility
    rng = np.random.default_rng(SEED)
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL))).astype(np.float32)
    conv_b = np.zeros(FILTERS, dtype=np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / FILTERS), (C, FILTERS))).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(best_epoch + 1):
        perm = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = perm[s:s+BATCH]
            xb, yb = X_all_n[idx], y[idx]
            logits, pooled, conv_out = forward(xb)
            g_logits = loss_grad(logits, yb)

            g_lin_w = g_logits.T @ pooled
            g_lin_b = g_logits.sum(axis=0)

            g_pooled = g_logits @ lin_w
            g_conv_out = np.zeros_like(conv_out)
            for b in range(len(xb)):
                for f in range(FILTERS):
                    max_pos = np.argmax(conv_out[b, f])
                    g_conv_out[b, f, max_pos] = g_pooled[b, f]

            g_conv_out[conv_out <= 0] = 0.0

            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    idx_k = k - 1
                    if idx_k == -1:
                        g_conv_w[f, k] = np.sum(g_conv_out[:, f, 1:] * xb[:, :-1])
                    elif idx_k == 0:
                        g_conv_w[f, k] = np.sum(g_conv_out[:, f, :] * xb)
                    else:
                        g_conv_w[f, k] = np.sum(g_conv_out[:, f, :-1] * xb[:, 1:])
                g_conv_b[f] = g_conv_out[:, f, :].sum()

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    conv_w, conv_b, lin_w, lin_b = params
    magic = 0x434E4E31  # 'CNN1'
    # Sizes: d=64, C=2, K=3, F=8
    header = struct.pack("<5i", magic, d, C, KERNEL, FILTERS)
    body = (mean.tobytes() + std.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(0x434E4E31), d, C, K, F (int32 each),
 *   mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[C][F], lin_b[C] (all float32). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], F = hd[4];
    if (d != 64 || C != 2 || K != 3 || F != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (d + d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input = malloc(d * sizeof(float));
    float *conv_out = malloc(F * d * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            input[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1d with padding=1, kernel=3, stride=1
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int p = 0; p < d; p++) {
                float acc = b;
                // k = 0 -> idx = p-1
                if (p > 0) acc += input[p-1] * w[0];
                // k = 1 -> idx = p
                acc += input[p] * w[1];
                // k = 2 -> idx = p+1
                if (p + 1 < d) acc += input[p+1] * w[2];
                // ReLU
                conv_out[f * d + p] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f * d];
            for (int p = 1; p < d; p++) {
                float v = conv_out[f * d + p];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            const float *w = lin_w + c * F;
            for (int f = 0; f < F; f++) acc += pooled[f] * w[f];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(input); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```