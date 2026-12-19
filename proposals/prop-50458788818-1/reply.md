```hypothesis
Family: label-cnn1d (1D CNN with 16 filters, kernel 3, global max pooling, linear output).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small CNN can detect better than per-position linear embeddings.
Failure: If dev accuracy <= label-linear, then anomalies are not locally structured or linear per-position features suffice.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: input 64x1 -> Conv1d(16 filters, kernel=3, padding=1) -> ReLU -> GlobalMaxPool -> Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, max_epochs=100, early stopping on last 20% validation split.
Weights format: magic 0x434E4E31, input_len, kernel_size, num_filters, num_classes;
float32 conv_W[F][1][K], conv_b[F], fc_W[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 3e-3, 1e-4, 64, 100
PATIENCE = 10
VAL_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def byte_to_float(b):
    # inverse of (x+4)/8*255 rounded and clipped
    return (b.astype(np.float32) / 255.0) * 8.0 - 4.0

def cross_entropy_loss(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    N, L = X_bytes.shape
    assert L == 64

    X = byte_to_float(X_bytes)[:, :, None]  # (N, 64, 1)

    # split validation (last 20%)
    val_size = int(N * VAL_FRACTION)
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]
    n_train = train_X.shape[0]

    rng = np.random.default_rng(SEED)

    # hyperparameters
    K = 3
    F = 16
    pad = K // 2

    # initialize weights
    conv_W = rng.normal(0, math.sqrt(2.0 / (1 * K)), (F, 1, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_W = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    param_names = ["conv_W", "conv_b", "fc_W", "fc_b"]
    adam_m = [np.zeros_like(p) for p in params]
    adam_v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch, training=True):
        # X_batch: (B, 64, 1)
        B = X_batch.shape[0]
        # im2col for conv
        X_pad = np.pad(X_batch, ((0,0),(pad,pad),(0,0)), mode='constant')
        cols = np.lib.stride_tricks.sliding_window_view(X_pad, (K, 1), axis=(1,2))  # (B, 64, 1, K, 1)
        cols = cols.reshape(B, 64, K)  # (B, 64, K)
        conv_out = np.einsum('bik,fk->bif', cols, conv_W[:,0,:]) + conv_b  # (B, 64, F)
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.max(axis=1)  # (B, F)
        logits = pool_out @ fc_W + fc_b  # (B, C)
        if training:
            cache = (X_batch, cols, conv_out, relu_out, pool_out)
            return logits, cache
        return logits, None

    def backward(cache, grad_logits):
        X_batch, cols, conv_out, relu_out, pool_out = cache
        B = X_batch.shape[0]
        # fc backward
        grad_fc_W = pool_out.T @ grad_logits  # (F, C)
        grad_fc_b = grad_logits.sum(axis=0)
        grad_pool = grad_logits @ fc_W.T  # (B, F)
        # max pool backward
        grad_relu = np.zeros_like(relu_out)
        max_idx = relu_out.argmax(axis=1)  # (B, F)
        for b in range(B):
            for f in range(F):
                grad_relu[b, max_idx[b, f], f] = grad_pool[b, f]
        # relu backward
        grad_conv = grad_relu * (conv_out > 0)
        # conv backward
        grad_conv_W = np.einsum('bif,bik->fk', grad_conv, cols)  # (F, K)
        grad_conv_b = grad_conv.sum(axis=(0,1))
        # no need to backprop to input
        return [grad_conv_W[:, None, :], grad_conv_b, grad_fc_W, grad_fc_b]

    best_val_loss = float('inf')
    best_epoch = 0
    best_params = None
    wait = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = train_X[idx], train_y[idx]
            logits, cache = forward(xb)
            loss, grad_logits = cross_entropy_loss(logits, yb)
            grads = backward(cache, grad_logits)
            # L2 regularization
            for i, p in enumerate(params):
                grads[i] += L2 * p
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = adam_m[i], adam_v[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation
        val_logits, _ = forward(val_X, training=False)
        val_loss, _ = cross_entropy_loss(val_logits, val_y)
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # retrain on full data for best_epoch+1 epochs
    if best_params is not None:
        params = best_params
        adam_m = [np.zeros_like(p) for p in params]
        adam_v = [np.zeros_like(p) for p in params]
        t = 0
        for epoch in range(best_epoch + 1):
            order = rng.permutation(N)
            for s in range(0, N, BATCH):
                idx = order[s:s+BATCH]
                xb, yb = X[idx], y[idx]
                logits, cache = forward(xb)
                loss, grad_logits = cross_entropy_loss(logits, yb)
                grads = backward(cache, grad_logits)
                for i, p in enumerate(params):
                    grads[i] += L2 * p
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = adam_m[i], adam_v[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    conv_W, conv_b, fc_W, fc_b = params

    # write weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5I", magic, L, K, F, C)
    body = (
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
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights format: magic 0x434E4E31, input_len, kernel_size, num_filters, num_classes;
 * float32 conv_W[F][1][K], conv_b[F], fc_W[F][C], fc_b[C]. */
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
    int L = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (L != 64 || K != 3 || F != 16 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int pad = K / 2;
    long expected = 20 + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_W = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_W = p; p += F * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc(L * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // convert to float: (byte/255)*8 - 4
        float in[L];
        for (int j = 0; j < L; j++) in[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // convolution with padding=1
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f * K;
            float b = conv_b[f];
            for (int t = 0; t < L; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    float val = (idx >= 0 && idx < L) ? in[idx] : 0.0f;
                    sum += val * w[kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < L; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_W[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pool_out); free(logits);
    return 0;
}
```