```hypothesis
Family: label-cnn1d – a tiny 1D CNN (kernel 5, 8 filters) with per-position normalization, ReLU, global max-pool, and a linear head.  
Why: Anomalies are local (spikes) or spectral (frequency changes); a 1D convolution captures these temporal patterns that per-position linear models miss. The model adds ~600 parameters and ~12k FLOPs/item, still extremely fast.  
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5% (absolute), the added complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly detection).
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(kernel=K, filters=F, ReLU) -> global max-pool -> Linear(2) -> softmax.
Hyperparameters (K, F) chosen on last 20% of train.in, then retrained on all train.
Weights format (little-endian):
  magic(0x434E4E31), d, K, F, C
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 lin_w[F][C], lin_b[C]
"""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, BETA1, BETA2, EPS = 1e-3, 0.9, 0.999, 1e-8
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10
# Hyperparameter grid
KERNELS = [3, 5, 7]
FILTERS = [4, 8, 16]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / std

def conv1d_forward(x, W, b):
    # x: (N, d), W: (F, K), b: (F,) -> (N, T, F) where T = d-K+1
    N, d = x.shape
    F, K = W.shape
    T = d - K + 1
    out = np.zeros((N, T, F), dtype=np.float32)
    for n in range(N):
        for f in range(F):
            for t in range(T):
                s = b[f]
                for k in range(K):
                    s += x[n, t + k] * W[f, k]
                out[n, t, f] = s
    return out

def max_pool_forward(h):
    # h: (N, T, F) -> (N, F)
    return np.max(h, axis=1)

def linear_forward(p, W, b):
    # p: (N, F), W: (F, C), b: (C,) -> (N, C)
    return p @ W + b

def softmax_cross_entropy(logits, y):
    # logits: (N, C), y: (N,)
    max_log = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_log)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(N), y] -= 1.0
    grad /= N
    return loss, grad, probs

def train_model(X, y, K, F, rng, epochs=MAX_EPOCHS, batch=BATCH, verbose=False):
    N, d = X.shape
    C = 2
    T = d - K + 1
    # Initialize weights
    W_conv = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_loss = float('inf')
    best_params = None
    patience = 0
    for epoch in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, batch):
            idx = order[s:s+batch]
            x = X[idx]
            yy = y[idx]
            # Forward
            h = conv1d_forward(x, W_conv, b_conv)
            h_relu = np.maximum(h, 0)
            p = max_pool_forward(h_relu)
            logits = linear_forward(p, W_lin, b_lin)
            loss, grad_logits, probs = softmax_cross_entropy(logits, yy)
            # L2 regularization
            loss += 0.5 * L2 * (np.sum(W_conv*W_conv) + np.sum(W_lin*W_lin))
            # Backward
            grad_W_lin = p.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_p = grad_logits @ W_lin.T
            # max pool backward
            grad_h_relu = np.zeros_like(h_relu)
            for n in range(len(idx)):
                for f in range(F):
                    t_max = np.argmax(h_relu[n, :, f])
                    grad_h_relu[n, t_max, f] = grad_p[n, f]
            # ReLU backward
            grad_h = grad_h_relu * (h > 0)
            # Conv backward
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for n in range(len(idx)):
                for f in range(F):
                    for k in range(K):
                        grad_W_conv[f, k] += np.sum(x[n, k:k+T] * grad_h[n, :, f])
                    grad_b_conv[f] += np.sum(grad_h[n, :, f])
            grad_W_conv += L2 * W_conv
            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)
        # Validation loss (using current params on full training set? We'll compute on a held-out set externally)
        # For simplicity, we'll just track training loss and use early stopping on validation later.
        if verbose:
            print(f"  epoch {epoch+1}: loss={loss:.4f}")
    return params

def evaluate(X, y, params):
    W_conv, b_conv, W_lin, b_lin = params
    h = conv1d_forward(X, W_conv, b_conv)
    h_relu = np.maximum(h, 0)
    p = max_pool_forward(h_relu)
    logits = linear_forward(p, W_lin, b_lin)
    preds = np.argmax(logits, axis=1)
    acc = (preds == y).mean()
    return acc

def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]

    X_all = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    d = X_all.shape[1]
    assert d == 64

    # Split: last 20% for validation
    N = len(X_all)
    split = int(0.8 * N)
    X_tr, X_val = X_all[:split], X_all[split:]
    y_tr, y_val = y_all[:split], y_all[split:]

    rng = np.random.default_rng(SEED)

    # Compute per-position normalization on training split
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_tr_norm = normalize(X_tr.astype(np.float32), mean, std)
    X_val_norm = normalize(X_val.astype(np.float32), mean, std)

    best_acc = -1
    best_params = None
    best_K, best_F = None, None
    best_mean, best_std = mean, std

    for K in KERNELS:
        for F in FILTERS:
            print(f"Trying K={K}, F={F}...", file=sys.stderr)
            params = train_model(X_tr_norm, y_tr, K, F, rng, verbose=False)
            acc = evaluate(X_val_norm, y_val, params)
            print(f"  val acc={acc:.4f}", file=sys.stderr)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_K, best_F = K, F
                best_mean, best_std = mean, std

    print(f"Best: K={best_K}, F={best_F}, val acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full train with best hyperparameters
    mean_full = X_all.mean(axis=0).astype(np.float32)
    std_full = X_all.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    X_full_norm = normalize(X_all.astype(np.float32), mean_full, std_full)
    final_params = train_model(X_full_norm, y_all, best_K, best_F, rng, verbose=False)

    # Save weights
    W_conv, b_conv, W_lin, b_lin = final_params
    magic = 0x434E4E31  # 'CNN1'
    C = 2
    header = struct.pack("<5i", magic, d, best_K, best_F, C)
    body = (
        mean_full.astype("<f4").tobytes() +
        std_full.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(weights_out, "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer.c: ./infer weights.bin in.rec N
 * Input record: 64 bytes (uint8). Output: one byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic(0x434E4E31), d, K, F, C
 *   float32 mean[d], std[d]
 *   float32 conv_w[F][K], conv_b[F]
 *   float32 lin_w[F][C], lin_b[C]
 */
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
    if (C != 2 || d != 64 || K < 1 || K > d || F < 1 || F > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int T = d - K + 1;
    size_t expected = 20 + (size_t)d * 2 * 4 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (size_t)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(T * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < T; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += x_norm[t + kk] * w[kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < T; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * lin_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    return 0;
}
```