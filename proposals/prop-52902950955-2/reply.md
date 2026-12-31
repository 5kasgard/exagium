```hypothesis
Family: label-cnn1d (1D convolution + global max pooling).  
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in a 64-sample sinusoid. A small 1D CNN with kernel size 5 can detect these local deviations better than a linear model, while global max pooling gives translation invariance and a tiny footprint.  
Failure signal: If dev accuracy ≤ label-linear (≈0.95) or instructions/item ≥ 2× label-linear, the family does not justify its complexity.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score → conv1d(K=16, L=5, padding=same) → ReLU → global max pool → dense(2).
Adam lr=1e-3, batch=64, early stopping on last 20% of train.in (file order), then retrain on all data."""
import json, math, struct, sys

import numpy as np

K, L, LR, BATCH, SEED = 16, 5, 1e-3, 64, 1
MAX_EPOCHS, PATIENCE = 200, 10
VAL_FRAC = 0.2  # last 20% for tuning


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
    assert d == 64 and C == 2 and L % 2 == 1

    rng = np.random.default_rng(SEED)

    # per-position normalization on ALL training data
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X.astype(np.float32) - mu) / sd)

    # split: last 20% for validation (file order)
    n = X_norm.shape[0]
    val_sz = int(n * VAL_FRAC)
    tr_X, val_X = X_norm[:-val_sz], X_norm[-val_sz:]
    tr_y, val_y = y[:-val_sz], y[-val_sz:]

    # model parameters
    W_conv = (rng.uniform(-1, 1, (K, L)) * math.sqrt(6.0 / L)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_dense = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_dense, b_dense]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Z, train=True):
        # Z: (N, d)
        N = Z.shape[0]
        pad = L // 2
        # im2col for conv1d same padding
        col = np.zeros((N, d, L), np.float32)
        for j in range(d):
            start = j - pad
            for l in range(L):
                idx = start + l
                if 0 <= idx < d:
                    col[:, j, l] = Z[:, idx]
        # conv: (N, d, L) @ (L, K) -> (N, d, K)
        conv_out = np.einsum('njl,lk->njk', col, W_conv) + b_conv
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.max(axis=1)  # (N, K)
        logits = pool_out @ W_dense + b_dense
        return logits, pool_out, relu_out, conv_out, col

    def loss_grad(logits, yy):
        # softmax cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return probs.astype(np.float32) / len(yy)

    best_val_acc, best_epoch, wait = -1, 0, 0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(tr_X.shape[0])
        for s in range(0, tr_X.shape[0], BATCH):
            idx = order[s:s + BATCH]
            z, yy = tr_X[idx], tr_y[idx]
            logits, pool_out, relu_out, conv_out, col = forward(z)
            g_logits = loss_grad(logits, yy)

            # dense grad
            g_W_dense = pool_out.T @ g_logits
            g_b_dense = g_logits.sum(0)
            g_pool = g_logits @ W_dense.T

            # relu grad
            g_relu = g_pool[:, None, :] * (relu_out > 0)

            # conv grad
            g_W_conv = np.einsum('njl,njk->lk', col, g_relu)
            g_b_conv = g_relu.sum(axis=(0, 1))

            grads = [g_W_conv, g_b_conv, g_W_dense, g_b_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        val_logits, _, _, _, _ = forward(val_X)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == val_y).mean()
        if val_acc > best_val_acc + 1e-6:
            best_val_acc, best_epoch, wait = val_acc, epoch, 0
            best_params = [p.copy() for p in params]
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # retrain on full data for best_epoch+1 epochs
    params = [p.copy() for p in best_params]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_norm[idx], y[idx]
            logits, pool_out, relu_out, conv_out, col = forward(z)
            g_logits = loss_grad(logits, yy)
            g_W_dense = pool_out.T @ g_logits
            g_b_dense = g_logits.sum(0)
            g_pool = g_logits @ W_dense.T
            g_relu = g_pool[:, None, :] * (relu_out > 0)
            g_W_conv = np.einsum('njl,njk->lk', col, g_relu)
            g_b_conv = g_relu.sum(axis=(0, 1))
            grads = [g_W_conv, g_b_conv, g_W_dense, g_b_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    W_conv, b_conv, W_dense, b_dense = params

    # export: magic, d, K, L, C; then mu[d], sd[d], W_conv[K][L], b_conv[K], W_dense[K][C], b_dense[C]
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5I", magic, d, K, L, C)
    body = (mu.tobytes() + sd.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_dense.astype("<f4").tobytes() + b_dense.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || C != 2 || L % 2 == 0 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)K * L + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (long)K * L;
    const float *W_dense = b_conv + K;
    const float *b_dense = W_dense + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int pad = L / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float norm[64];
        for (int j = 0; j < d; j++)
            norm[j] = (xi[j] - mu[j]) / sd[j];

        float max_vals[16] = {0};
        for (int f = 0; f < K; f++) max_vals[f] = -INFINITY;

        for (int f = 0; f < K; f++) {
            const float *wf = W_conv + (long)f * L;
            for (int j = 0; j < d; j++) {
                float sum = b_conv[f];
                for (int l = 0; l < L; l++) {
                    int idx = j - pad + l;
                    if (idx >= 0 && idx < d)
                        sum += norm[idx] * wf[l];
                }
                if (sum < 0) sum = 0;          // ReLU
                if (sum > max_vals[f]) max_vals[f] = sum;
            }
        }

        float scores[2] = {b_dense[0], b_dense[1]};
        for (int f = 0; f < K; f++) {
            scores[0] += max_vals[f] * W_dense[(long)f * C + 0];
            scores[1] += max_vals[f] * W_dense[(long)f * C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```