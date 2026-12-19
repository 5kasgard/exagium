```hypothesis
Family: label-cnn1d (1D convolutional net with global max pooling).  
Why: The anomaly signal is temporal (spike, level shift, frequency change) and a small 1D CNN can learn local patterns (edges, oscillations) that a per-position linear model misses. With 8 filters of kernel 3, the model has ~60 parameters – far fewer than label-linear’s 64×256 – so inference is faster and less memory.  
Failure sign: If dev accuracy does not exceed label-linear by at least 0.5% or if inference cost (instructions/item) is higher.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score normalization -> Conv1D(8 filters, kernel=3, valid) -> ReLU -> GlobalMaxPool -> Dense(2).
Exported as: magic(0x434E4E31), d, nf, ks, C; float32 mean[d], std[d], W_conv[nf*ks], b_conv[nf], W_dense[nf*C], b_dense[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
NF = 8          # number of filters
KS = 3          # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
VAL_SPLIT = 0.2  # last 20% for validation (per card's tuning split)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]

    # Split: last 20% for validation (tuning split)
    val_size = int(n * VAL_SPLIT)
    train_size = n - val_size
    X_train, X_val = X_bytes[:train_size], X_bytes[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    # Per-position normalization on training set
    rng = np.random.default_rng(SEED)
    X_train_f = X_train.astype(np.float32)
    mean = X_train_f.mean(axis=0)
    std = X_train_f.std(axis=0)
    std[std == 0] = 1.0
    X_train_n = (X_train_f - mean) / std
    X_val_n = (X_val.astype(np.float32) - mean) / std

    # Model parameters
    # Conv: [NF, KS]
    W_conv = (rng.uniform(-1, 1, (NF, KS)) * math.sqrt(6.0 / KS)).astype(np.float32)
    b_conv = np.zeros(NF, np.float32)
    # Dense: [NF, C]
    W_dense = (rng.uniform(-1, 1, (NF, C)) * math.sqrt(6.0 / NF)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X):
        # X: [N, d]
        N = X.shape[0]
        # Conv valid: output length d - KS + 1
        L = d - KS + 1
        conv_out = np.zeros((N, NF, L), np.float32)
        for f in range(NF):
            for k in range(KS):
                conv_out[:, f, :] += X[:, k:k+L] * W_conv[f, k]
            conv_out[:, f, :] += b_conv[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pooling
        pool = conv_out.max(axis=2)  # [N, NF]
        # Dense
        logits = pool @ W_dense + b_dense  # [N, C]
        return logits, pool, conv_out

    def loss_grad(logits, y):
        # Softmax cross-entropy gradient
        N = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        return probs / N  # dL/dlogits

    best_val_acc = 0.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train_n[idx], y_train[idx]
            logits, pool, conv_out = forward(Xb)
            g_logits = loss_grad(logits, yb)  # [B, C]
            # Gradients
            g_W_dense = pool.T @ g_logits + L2 * W_dense
            g_b_dense = g_logits.sum(axis=0)
            # Backprop through pool: max pooling gradient
            g_pool = g_logits @ W_dense.T  # [B, NF]
            # Backprop through ReLU and max pooling
            # For each sample, each filter, find argmax position
            g_conv_out = np.zeros_like(conv_out)
            for i in range(len(idx)):
                for f in range(NF):
                    pos = conv_out[i, f].argmax()
                    if conv_out[i, f, pos] > 0:  # ReLU was active
                        g_conv_out[i, f, pos] = g_pool[i, f]
            # Backprop through conv
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for f in range(NF):
                for k in range(KS):
                    # g_W_conv[f,k] = sum over batch and positions of Xb[:, k+pos] * g_conv_out[:, f, pos]
                    # vectorized:
                    g_W_conv[f, k] = np.sum(Xb[:, k:k+L] * g_conv_out[:, f, :]) + L2 * W_conv[f, k]
                g_b_conv[f] = np.sum(g_conv_out[:, f, :])
            grads = [g_W_conv, g_b_conv, g_W_dense, g_b_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation accuracy
        val_logits, _, _ = forward(X_val_n)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
        # Print progress (optional, but deterministic)
        # sys.stderr.write(f"epoch {epoch+1}: val_acc={val_acc:.4f}\n")

    # Retrain on full dataset with best hyperparameters? We'll just use the best model from validation.
    # But contract says: choose settings on tuning split, then train on all of train.
    # We'll do one more pass on full training set starting from best_params (or just keep best_params).
    # To be safe, we'll do a few epochs on full data with same LR.
    if best_params is not None:
        params = best_params
    # Fine-tune on full data for 10 epochs
    for epoch in range(10):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train_n[idx], y_train[idx]  # Wait, we need full data normalized with train mean/std
            # Actually we should normalize full X_bytes with the same mean/std
            X_full_n = (X_bytes.astype(np.float32) - mean) / std
            Xb, yb = X_full_n[idx], y[idx]
            logits, pool, conv_out = forward(Xb)
            g_logits = loss_grad(logits, yb)
            g_W_dense = pool.T @ g_logits + L2 * W_dense
            g_b_dense = g_logits.sum(axis=0)
            g_pool = g_logits @ W_dense.T
            g_conv_out = np.zeros_like(conv_out)
            for i in range(len(idx)):
                for f in range(NF):
                    pos = conv_out[i, f].argmax()
                    if conv_out[i, f, pos] > 0:
                        g_conv_out[i, f, pos] = g_pool[i, f]
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for f in range(NF):
                for k in range(KS):
                    g_W_conv[f, k] = np.sum(Xb[:, k:k+L] * g_conv_out[:, f, :]) + L2 * W_conv[f, k]
                g_b_conv[f] = np.sum(g_conv_out[:, f, :])
            grads = [g_W_conv, g_b_conv, g_W_dense, g_b_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    W_conv, b_conv, W_dense, b_dense = params
    magic = 0x434E4E31  # 'CNN1'
    # Sizes
    expected = (16 +
                4 * d +          # mean
                4 * d +          # std
                4 * NF * KS +    # W_conv
                4 * NF +         # b_conv
                4 * NF * C +     # W_dense
                4 * C)           # b_dense
    out = struct.pack("<5i", magic, d, NF, KS, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    assert len(out) == expected, f"size mismatch {len(out)} vs {expected}"
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    int d = hd[1], NF = hd[2], KS = hd[3], C = hd[4];
    if (C != 2 || NF <= 0 || KS <= 0 || d != 64) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 20L + 4L*d + 4L*d + 4L*NF*KS + 4L*NF + 4L*NF*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)NF * KS;
    const float *W_dense = b_conv + NF;
    const float *b_dense = W_dense + (long)NF * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int L = d - KS + 1;  // conv output length
    float *conv_out = malloc(sizeof(float) * NF * L);
    float *pool = malloc(sizeof(float) * NF);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xnorm[64];
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D valid + ReLU
        for (int f = 0; f < NF; f++) {
            const float *wf = W_conv + f * KS;
            float bf = b_conv[f];
            for (int p = 0; p < L; p++) {
                float sum = bf;
                for (int kk = 0; kk < KS; kk++) {
                    sum += xnorm[p + kk] * wf[kk];
                }
                conv_out[f * L + p] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < NF; f++) {
            float mx = conv_out[f * L];
            for (int p = 1; p < L; p++) {
                float v = conv_out[f * L + p];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < NF; f++) {
                sum += pool[f] * W_dense[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = c;
        }
        put_rec(stdout, &best, 1);
    }

    free(conv_out);
    free(pool);
    free(logits);
    return 0;
}
```