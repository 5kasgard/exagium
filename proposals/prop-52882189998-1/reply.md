```hypothesis
Family: cnn1d (1D convolution + global max pooling + linear). The 64-sample windows have local temporal structure (spikes, level shifts, frequency changes) that a linear model misses. A tiny CNN with 8 filters of kernel 3 captures local patterns; global max pooling gives translation invariance and reduces to 8 features. Expect >0.975 accuracy at <10k instructions/item. If accuracy <=0.970, the model is too weak.
```
```python
"""cnn1d family for anomaly detection: 1D conv (8 filters, kernel 3) + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x434E4E31, d, K, F, C; float32 mean[d], inv_std[d],
conv_W[F*K], conv_b[F], fc_W[C*F], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on validation split)
SEED = 1
LR = 1e-3
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10
KERNEL_SIZE = 3
NUM_FILTERS = 8
VAL_FRACTION = 0.2  # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, inv_std):
    return (X.astype(np.float32) - mean) * inv_std

def sliding_windows(X, K):
    """X: (B, d) -> (B, d-K+1, K)"""
    B, d = X.shape
    strides = (X.strides[0], X.strides[1], X.strides[1])
    return np.lib.stride_tricks.as_strided(X, shape=(B, d - K + 1, K), strides=strides)

def forward(X, params, training=False):
    mean, inv_std, conv_W, conv_b, fc_W, fc_b = params
    Xn = normalize(X, mean, inv_std)  # (B, d)
    windows = sliding_windows(Xn, KERNEL_SIZE)  # (B, L, K) where L = d-K+1
    # conv: (B, L, K) @ (F, K)^T -> (B, L, F)
    conv_out = np.einsum('blk,fk->blf', windows, conv_W) + conv_b
    conv_out = np.maximum(conv_out, 0)  # ReLU
    # global max pool over L
    pool_out = np.max(conv_out, axis=1)  # (B, F)
    # linear
    logits = pool_out @ fc_W.T + fc_b  # (B, C)
    if training:
        return logits, conv_out, pool_out
    return logits

def loss_and_grad(X, y, params):
    mean, inv_std, conv_W, conv_b, fc_W, fc_b = params
    B = X.shape[0]
    logits, conv_out, pool_out = forward(X, params, training=True)
    # softmax cross-entropy
    max_logits = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
    # gradient
    dlogits = probs.copy()
    dlogits[np.arange(B), y] -= 1.0
    dlogits /= B
    # fc
    dfc_W = dlogits.T @ pool_out
    dfc_b = dlogits.sum(axis=0)
    dpool = dlogits @ fc_W
    # max pool backprop
    dconv_out = np.zeros_like(conv_out)
    argmax_idx = np.argmax(conv_out, axis=1)  # (B, F)
    dconv_out[np.arange(B)[:, None], argmax_idx, np.arange(NUM_FILTERS)] = dpool
    # ReLU
    dconv_out *= (conv_out > 0)
    # conv
    windows = sliding_windows(normalize(X, mean, inv_std), KERNEL_SIZE)
    dconv_W = np.einsum('blk,blf->fk', windows, dconv_out)
    dconv_b = dconv_out.sum(axis=(0,1))
    # no need for dx
    grads = (np.zeros_like(mean), np.zeros_like(inv_std), dconv_W, dconv_b, dfc_W, dfc_b)
    return loss, grads

def adam_update(params, grads, state, t, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
    new_params = []
    new_state = []
    for p, g, (m, v) in zip(params, grads, state):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
        new_params.append(p)
        new_state.append((m, v))
    return new_params, new_state

def accuracy(X, y, params):
    logits = forward(X, params)
    pred = np.argmax(logits, axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Split: last 20% for validation
    n_val = int(n * VAL_FRACTION)
    n_train = n - n_val
    idx = np.arange(n)
    # validation is last 20% in file order
    train_idx = idx[:n_train]
    val_idx = idx[n_train:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # Compute normalization on training split
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    inv_std = 1.0 / std

    # Initialize parameters
    # conv_W: (F, K), conv_b: (F,), fc_W: (C, F), fc_b: (C,)
    conv_W = rng.normal(0, math.sqrt(2.0 / (KERNEL_SIZE)), size=(NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    fc_W = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), size=(C, NUM_FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [mean, inv_std, conv_W, conv_b, fc_W, fc_b]
    # Adam state for trainable params (conv_W, conv_b, fc_W, fc_b)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params[2:]]

    best_val_loss = float('inf')
    best_params = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        # Shuffle training data
        perm = rng.permutation(n_train)
        X_train_shuf = X_train[perm]
        y_train_shuf = y_train[perm]

        epoch_loss = 0.0
        num_batches = 0
        for s in range(0, n_train, BATCH):
            X_batch = X_train_shuf[s:s+BATCH]
            y_batch = y_train_shuf[s:s+BATCH]
            loss, grads = loss_and_grad(X_batch, y_batch, params)
            epoch_loss += loss * len(X_batch)
            num_batches += 1
            # Update only trainable params (indices 2..5)
            trainable_params = params[2:]
            trainable_grads = grads[2:]
            trainable_params, state = adam_update(trainable_params, trainable_grads, state, epoch)
            params[2:] = trainable_params

        epoch_loss /= n_train
        val_loss, _ = loss_and_grad(X_val, y_val, params)
        val_acc = accuracy(X_val, y_val, params)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_params = [p.copy() for p in params]
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    # Retrain on full dataset for best_epoch epochs
    # Recompute normalization on full data
    mean_full = X.mean(axis=0).astype(np.float32)
    std_full = X.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    inv_std_full = 1.0 / std_full

    # Reinitialize with best_params but use full normalization
    # We'll keep the learned weights and biases, only replace mean and inv_std
    final_params = [mean_full, inv_std_full, best_params[2], best_params[3], best_params[4], best_params[5]]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in final_params[2:]]

    for epoch in range(1, best_epoch + 1):
        perm = rng.permutation(n)
        X_shuf = X[perm]
        y_shuf = y[perm]
        for s in range(0, n, BATCH):
            X_batch = X_shuf[s:s+BATCH]
            y_batch = y_shuf[s:s+BATCH]
            _, grads = loss_and_grad(X_batch, y_batch, final_params)
            trainable_params = final_params[2:]
            trainable_grads = grads[2:]
            trainable_params, state = adam_update(trainable_params, trainable_grads, state, epoch)
            final_params[2:] = trainable_params

    # Pack weights
    mean, inv_std, conv_W, conv_b, fc_W, fc_b = final_params
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, KERNEL_SIZE, NUM_FILTERS, C)
    body = (
        mean.astype("<f4").tobytes() +
        inv_std.astype("<f4").tobytes() +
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
/* cnn1d inference: ./infer weights.bin in.rec N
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)C * F * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *inv_std = mean + d;
    const float *conv_W = inv_std + d;
    const float *conv_b = conv_W + (long)F * K;
    const float *fc_W = conv_b + F;
    const float *fc_b = fc_W + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float conv_out[62][8];
    float pool[8];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) * inv_std[j];
        }

        // convolution + ReLU
        int L = d - K + 1; // 62
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f * K;
            float b = conv_b[f];
            for (int t = 0; t < L; t++) {
                float sum = b;
                sum += norm[t] * w[0];
                sum += norm[t+1] * w[1];
                sum += norm[t+2] * w[2];
                conv_out[t][f] = sum > 0 ? sum : 0;
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[0][f];
            for (int t = 1; t < L; t++) {
                if (conv_out[t][f] > maxv) maxv = conv_out[t][f];
            }
            pool[f] = maxv;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            const float *w = fc_W + c * F;
            for (int f = 0; f < F; f++) sum += pool[f] * w[f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        out_byte = best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```