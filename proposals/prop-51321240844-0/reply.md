```hypothesis
Family: label-conv1d-tiny. A tiny 1D CNN (8 filters, kernel 3) with global average pooling and a dense layer, on per-position z-scored inputs. Captures local temporal patterns (spikes, level shifts, frequency changes) better than linear per-position model. If dev accuracy does not exceed label-linear by at least 0.5%, the family is not worthwhile.
```

```python
"""label-conv1d-tiny: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> conv1d (kernel=3, n_filters) -> ReLU -> global avg pool -> dense(2).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Weights format: magic 0x414E4F4D, int32 d, n_filters, kernel_size, C; float32 mean[d], std[d],
conv_w[kernel_size][n_filters], conv_b[n_filters], dense_w[n_filters][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

# Base hyperparameters (will be tuned on validation split)
SEED = 1
KERNEL_SIZE = 3
GRID = {
    "n_filters": [4, 8, 16],
    "lr": [0.001, 0.01],
    "epochs": [30],
    "batch": [64],
    "l2": [1e-4],
}
MAX_EPOCHS_FULL = 50
VAL_FRACTION = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_patches(X, k):
    """X: (n, d) -> (n, d-k+1, k)"""
    n, d = X.shape
    patches = np.lib.stride_tricks.sliding_window_view(X, k, axis=1)
    return patches  # (n, d-k+1, k)


def softmax_cross_entropy_grad(logits, y):
    """logits: (n, C), y: (n,) -> grad wrt logits: (n, C)"""
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n


def train_config(X_tr, y_tr, X_val, y_val, n_filters, lr, epochs, batch, l2, rng):
    n, d = X_tr.shape
    C = 2
    k = KERNEL_SIZE
    n_patches = d - k + 1

    # Initialize weights
    conv_w = (rng.uniform(-1, 1, (k, n_filters)) * math.sqrt(6.0 / k)).astype(np.float32)
    conv_b = np.zeros(n_filters, np.float32)
    dense_w = (rng.uniform(-1, 1, (n_filters, C)) * math.sqrt(6.0 / n_filters)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_params = None

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X_tr[idx]  # (b, d)
            yb = y_tr[idx]  # (b,)

            # Forward
            patches = extract_patches(xb, k)                 # (b, P, k)
            conv_out = patches @ conv_w + conv_b              # (b, P, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)                  # (b, F)
            logits = pool_out @ dense_w + dense_b             # (b, C)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, yb)  # (b, C)

            # Backward
            # dense
            grad_dense_w = pool_out.T @ grad_logits + l2 * dense_w
            grad_dense_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ dense_w.T                # (b, F)

            # pool (average)
            grad_relu = grad_pool[:, None, :] / n_patches      # (b, 1, F) -> broadcast to (b, P, F)

            # ReLU
            grad_conv = grad_relu * (conv_out > 0)             # (b, P, F)

            # conv
            # patches: (b, P, k), grad_conv: (b, P, F)
            # grad_conv_w = patches^T @ grad_conv  (sum over b and P)
            grad_conv_w = np.einsum('bpk,bpf->kf', patches, grad_conv) + l2 * conv_w
            grad_conv_b = grad_conv.sum(axis=(0, 1))

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # Validation accuracy
        patches_val = extract_patches(X_val, k)
        conv_out_val = patches_val @ conv_w + conv_b
        relu_out_val = np.maximum(conv_out_val, 0)
        pool_out_val = relu_out_val.mean(axis=1)
        logits_val = pool_out_val @ dense_w + dense_b
        pred_val = logits_val.argmax(axis=1)
        val_acc = (pred_val == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    return best_val_acc, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    # Split: last 20% for validation (tuning split)
    n_val = int(n * VAL_FRACTION)
    n_tr = n - n_val
    X_tr, X_val = X[:n_tr], X[n_tr:]
    y_tr, y_val = y[:n_tr], y[n_tr:]

    # Compute normalization on training split
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    X_tr_norm = ((X_tr - mean) / std).astype(np.float32)
    X_val_norm = ((X_val - mean) / std).astype(np.float32)

    # Grid search
    rng = np.random.default_rng(SEED)
    best_overall = None
    best_score = -1.0
    best_cfg = None

    for n_filters in GRID["n_filters"]:
        for lr in GRID["lr"]:
            for epochs in GRID["epochs"]:
                for batch in GRID["batch"]:
                    for l2 in GRID["l2"]:
                        # Deterministic seed per config
                        cfg_seed = hash((n_filters, lr, epochs, batch, l2)) & 0xFFFFFFFF
                        cfg_rng = np.random.default_rng(cfg_seed)
                        val_acc, params = train_config(X_tr_norm, y_tr, X_val_norm, y_val,
                                                       n_filters, lr, epochs, batch, l2, cfg_rng)
                        if val_acc > best_score:
                            best_score = val_acc
                            best_cfg = (n_filters, lr, epochs, batch, l2)
                            best_overall = params

    print(f"Best config: n_filters={best_cfg[0]}, lr={best_cfg[1]}, val_acc={best_score:.4f}", file=sys.stderr)

    # Retrain on all data with best config
    n_filters, lr, epochs, batch, l2 = best_cfg
    mean_all = X.mean(axis=0).astype(np.float32)
    std_all = X.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    X_all_norm = ((X - mean_all) / std_all).astype(np.float32)

    cfg_seed = hash((n_filters, lr, MAX_EPOCHS_FULL, batch, l2)) & 0xFFFFFFFF
    final_rng = np.random.default_rng(cfg_seed)
    _, final_params = train_config(X_all_norm, y, X_all_norm, y,  # dummy val, not used
                                   n_filters, lr, MAX_EPOCHS_FULL, batch, l2, final_rng)
    conv_w, conv_b, dense_w, dense_b = final_params

    # Save weights
    magic = 0x414E4F4D  # 'MONA' little-endian
    k = KERNEL_SIZE
    header = struct.pack("<5i", magic, d, n_filters, k, C)
    # mean, std
    body = mean_all.tobytes() + std_all.tobytes()
    # conv_w (k, n_filters) row-major
    body += conv_w.astype("<f4").tobytes()
    body += conv_b.astype("<f4").tobytes()
    # dense_w (n_filters, C)
    body += dense_w.astype("<f4").tobytes()
    body += dense_b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d-tiny inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_filters = hd[2], k = hd[3], C = hd[4];
    if (d != 64 || k != 3 || C != 2 || n_filters <= 0 || n_filters > 64) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 20L + 4L * (2L * d + (long)k * n_filters + n_filters + (long)n_filters * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)k * n_filters;
    const float *dense_w = conv_b + n_filters;
    const float *dense_b = dense_w + (long)n_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *patch = malloc(sizeof(float) * k);
    float *conv_out = malloc(sizeof(float) * n_filters);
    float *pool_sum = malloc(sizeof(float) * n_filters);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // Normalize and compute conv on the fly with sliding window
        // We'll accumulate pool_sum directly
        for (int f = 0; f < n_filters; f++) pool_sum[f] = 0.0f;

        // First, normalize all 64 samples into a local buffer
        float norm[64];
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Sliding window convolution
        int n_patches = d - k + 1;
        for (int p = 0; p < n_patches; p++) {
            // compute conv_out for this patch
            for (int f = 0; f < n_filters; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < k; kk++) {
                    sum += norm[p + kk] * conv_w[kk * n_filters + f];
                }
                conv_out[f] = sum > 0.0f ? sum : 0.0f;  // ReLU
                pool_sum[f] += conv_out[f];
            }
        }

        // Global average pooling
        for (int f = 0; f < n_filters; f++) pool_sum[f] /= n_patches;

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < n_filters; f++) {
                sum += pool_sum[f] * dense_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(patch); free(conv_out); free(pool_sum); free(logits);
    return 0;
}
```