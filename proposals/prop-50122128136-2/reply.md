```hypothesis
Family: label-cnn1d – a tiny 1D CNN (8 filters, kernel 5, ReLU, global average pooling, linear) for 64-byte windows.
Why: anomalies are local temporal patterns (spike, level shift, frequency change) in sinusoids; a small CNN captures such features better than a linear model on raw bytes while adding only ~66 parameters and ~2k multiply-adds per item.
Failure signal: dev accuracy not exceeding label-linear, or CPU cost per item more than 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: input 64 -> norm -> Conv1D(8 filters, kernel 5, padding same) -> ReLU -> GlobalAvgPool -> Linear(2).
Exported binary: magic 0x434E4E31, d, C, F, K; float32 conv_W[F][K], conv_b[F], linear_W[F][C], linear_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
F, K = 8, 5          # filters, kernel size
LR, L2, BATCH = 1e-3, 1e-4, 64
MAX_EPOCHS, SEED = 200, 1
VAL_FRACTION = 0.2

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

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5

    # Split: first 80% train, last 20% validation (tuning split)
    val_size = int(n * VAL_FRACTION)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    rng = np.random.default_rng(SEED)

    # He initialization for ReLU
    conv_W = (rng.standard_normal((F, K), dtype=np.float32) * math.sqrt(2.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    linear_W = (rng.standard_normal((F, C), dtype=np.float32) * math.sqrt(2.0 / F)).astype(np.float32)
    linear_b = np.zeros(C, dtype=np.float32)

    params = [conv_W, conv_b, linear_W, linear_b]
    param_names = ["conv_W", "conv_b", "linear_W", "linear_b"]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Precompute padded windows for convolution (valid indices with zero padding)
    pad = K // 2
    X_pad = np.pad(X, ((0,0),(pad,pad)), mode='constant')  # (n, 64+2*pad)
    # sliding window view: (n, 64, K)
    windows = np.lib.stride_tricks.sliding_window_view(X_pad, K, axis=1)  # (n, 64, K)

    def forward(x_win, y_batch=None):
        # x_win: (B, 64, K)
        conv = np.einsum('bik,fk->bif', x_win, conv_W) + conv_b  # (B, 64, F)
        h = np.maximum(conv, 0)
        pooled = h.mean(axis=1)  # (B, F)
        logits = pooled @ linear_W + linear_b  # (B, C)
        if y_batch is None:
            return logits, pooled, h, conv
        # softmax + cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y_batch)), y_batch] + 1e-12).mean()
        # gradient of loss w.r.t logits
        dlogits = probs.copy()
        dlogits[np.arange(len(y_batch)), y_batch] -= 1.0
        dlogits /= len(y_batch)
        return loss, dlogits, pooled, h, conv

    def backward(dlogits, pooled, h, conv, x_win):
        # dlogits: (B, C)
        dlinear_W = pooled.T @ dlogits + L2 * linear_W
        dlinear_b = dlogits.sum(axis=0)
        dpooled = dlogits @ linear_W.T  # (B, F)
        dh = dpooled[:, None, :] / 64.0  # (B, 1, F)
        dh = dh * (h > 0)  # ReLU gradient
        # dh shape (B, 64, F)
        dconv_W = np.einsum('bik,bif->fk', x_win, dh) + L2 * conv_W
        dconv_b = dh.sum(axis=(0,1))
        return [dconv_W, dconv_b, dlinear_W, dlinear_b]

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    for epoch in range(1, MAX_EPOCHS + 1):
        # Shuffle training indices
        rng.shuffle(train_idx)
        for s in range(0, len(train_idx), BATCH):
            idx = train_idx[s:s+BATCH]
            x_win = windows[idx]
            y_batch = y[idx]
            loss, dlogits, pooled, h, conv = forward(x_win, y_batch)
            grads = backward(dlogits, pooled, h, conv, x_win)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation accuracy
        val_win = windows[val_idx]
        val_logits, _, _, _ = forward(val_win)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y[val_idx]).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        # Early stopping if no improvement for 20 epochs
        if epoch - best_epoch >= 20:
            break

    # Retrain on full dataset for best_epoch epochs
    rng = np.random.default_rng(SEED)
    conv_W = (rng.standard_normal((F, K), dtype=np.float32) * math.sqrt(2.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    linear_W = (rng.standard_normal((F, C), dtype=np.float32) * math.sqrt(2.0 / F)).astype(np.float32)
    linear_b = np.zeros(C, dtype=np.float32)
    params = [conv_W, conv_b, linear_W, linear_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    all_idx = np.arange(n)
    for epoch in range(1, best_epoch + 1):
        rng.shuffle(all_idx)
        for s in range(0, n, BATCH):
            idx = all_idx[s:s+BATCH]
            x_win = windows[idx]
            y_batch = y[idx]
            loss, dlogits, pooled, h, conv = forward(x_win, y_batch)
            grads = backward(dlogits, pooled, h, conv, x_win)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, C, F, K; then float32 arrays in order
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, C, F, K)
    # Flatten in C order (row-major)
    weight_bytes = b""
    weight_bytes += params[0].astype("<f4").tobytes()  # conv_W (F, K)
    weight_bytes += params[1].astype("<f4").tobytes()  # conv_b (F)
    weight_bytes += params[2].astype("<f4").tobytes()  # linear_W (F, C)
    weight_bytes += params[3].astype("<f4").tobytes()  # linear_b (C)

    open(sys.argv[4], "wb").write(header + weight_bytes)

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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    size_t expected = 20 + (size_t)(F*K + F + F*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_W = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *linear_W = p; p += F * C;
    const float *linear_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pooled[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1, 1]
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;

        // Convolution + ReLU + Global Average Pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - K/2 + kk;
                    if (idx >= 0 && idx < d) acc += xf[idx] * conv_W[f * K + kk];
                }
                if (acc > 0.0f) sum += acc;
            }
            pooled[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sc = linear_b[c];
            for (int f = 0; f < F; f++) sc += pooled[f] * linear_W[f * C + c];
            scores[c] = sc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```