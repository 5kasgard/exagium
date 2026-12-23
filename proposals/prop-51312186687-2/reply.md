```hypothesis
Family: label-cnn1d (1D convolution + global max-pool + linear).
Why: The anomalies are local (spike, level shift, frequency change) in a 64-sample quantized sinusoid.
     A small 1D CNN with kernel size 3/5 can learn position-invariant detectors for these patterns,
     while global max-pooling aggregates the strongest response. This should beat a linear model
     on the same z-scored features with only ~2× the inference cost (≈1.5k FLOPs vs 0.8k).
Failure signal: If dev accuracy ≤ label-linear (≈0.90) or instructions/item > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN (conv -> ReLU -> global max-pool -> linear) for 64-byte ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Hyper-parameters chosen on last 20% of train.in (tuning split), then retrained on all 4000 rows.
Weights format (little-endian):
  int32 magic=0x434E4E31 ('CNN1'), d=64, H, K, C=2
  float32 mean[d], std[d]
  float32 W_conv[H][K], b_conv[H]
  float32 W_lin[H][C], b_lin[C]
"""
import json, math, struct, sys
import numpy as np

SEED = 1
GRID = {
    'H': [8, 16],
    'K': [3, 5],
    'lr': [1e-3, 3e-3],
    'l2': [1e-4, 1e-3],
}
EPOCHS_GRID = 30
EPOCHS_FULL = 50
BATCH = 64
VAL_FRACTION = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, std):
    return (X - mean) / std


def im2col(X, K):
    """X: (B, d) -> (B, d, K) with zero padding to keep length d."""
    pad = K // 2
    Xp = np.pad(X, ((0, 0), (pad, pad)), mode='constant')
    # sliding window view (requires numpy >= 1.20)
    return np.lib.stride_tricks.sliding_window_view(Xp, K, axis=1)  # (B, d, K)


def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad


class CNN1D:
    def __init__(self, d, H, K, C, rng):
        self.d, self.H, self.K, self.C = d, H, K, C
        # He init for conv, Xavier for linear
        self.W_conv = (rng.normal(0, math.sqrt(2.0 / K), (K, H))).astype(np.float32)
        self.b_conv = np.zeros(H, np.float32)
        self.W_lin = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
        self.b_lin = np.zeros(C, np.float32)
        # Adam state
        self.m = [np.zeros_like(p) for p in [self.W_conv, self.b_conv, self.W_lin, self.b_lin]]
        self.v = [np.zeros_like(p) for p in [self.W_conv, self.b_conv, self.W_lin, self.b_lin]]
        self.t = 0

    def forward(self, X_col):
        # X_col: (B, d, K)
        conv = X_col @ self.W_conv + self.b_conv          # (B, d, H)
        relu = np.maximum(conv, 0)
        pool = relu.max(axis=1)                           # (B, H)
        logits = pool @ self.W_lin + self.b_lin           # (B, C)
        self.cache = (X_col, conv, relu, pool)
        return logits

    def backward(self, grad_logits, l2):
        X_col, conv, relu, pool = self.cache
        B = X_col.shape[0]
        # linear
        grad_W_lin = pool.T @ grad_logits + l2 * self.W_lin
        grad_b_lin = grad_logits.sum(axis=0)
        grad_pool = grad_logits @ self.W_lin.T            # (B, H)
        # max-pool: route gradient to max positions
        grad_relu = np.zeros_like(relu)
        max_idx = np.argmax(relu, axis=1)                 # (B, H)
        b_idx = np.arange(B)[:, None]
        h_idx = np.arange(self.H)[None, :]
        grad_relu[b_idx, max_idx, h_idx] = grad_pool
        # ReLU
        grad_conv = grad_relu * (conv > 0)
        # conv
        grad_W_conv = np.sum(X_col.transpose(0, 2, 1) @ grad_conv, axis=0) + l2 * self.W_conv
        grad_b_conv = grad_conv.sum(axis=(0, 1))
        return [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

    def adam_step(self, grads, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        params = [self.W_conv, self.b_conv, self.W_lin, self.b_lin]
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * g * g
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def get_weights(self):
        return self.W_conv, self.b_conv, self.W_lin, self.b_lin


def evaluate(model, X, y, mean, std, K):
    Xn = normalize(X, mean, std)
    X_col = im2col(Xn, K)
    logits = model.forward(X_col)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def train_model(X_tr, y_tr, X_val, y_val, mean, std, H, K, lr, l2, epochs, rng):
    model = CNN1D(64, H, K, 2, rng)
    n = X_tr.shape[0]
    for _ in range(epochs):
        idx = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s + BATCH]
            Xb = normalize(X_tr[batch_idx], mean, std)
            Xb_col = im2col(Xb, K)
            logits = model.forward(Xb_col)
            _, grad = softmax_cross_entropy(logits, y_tr[batch_idx])
            grads = model.backward(grad, l2)
            model.adam_step(grads, lr)
    return model


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # split: last 20% for validation (tuning split)
    n = X.shape[0]
    val_size = int(n * VAL_FRACTION)
    X_tr, X_val = X[:-val_size], X[-val_size:]
    y_tr, y_val = y[:-val_size], y[-val_size:]

    # normalization stats on training split only
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    best_acc, best_cfg, best_model = -1, None, None
    for H in GRID['H']:
        for K in GRID['K']:
            for lr in GRID['lr']:
                for l2 in GRID['l2']:
                    rng = np.random.default_rng(SEED)
                    model = train_model(X_tr, y_tr, X_val, y_val, mean, std, H, K, lr, l2, EPOCHS_GRID, rng)
                    acc = evaluate(model, X_val, y_val, mean, std, K)
                    if acc > best_acc:
                        best_acc, best_cfg = acc, (H, K, lr, l2)
                        best_model = model

    print(f"Best config: H={best_cfg[0]}, K={best_cfg[1]}, lr={best_cfg[2]}, l2={best_cfg[3]}, val_acc={best_acc:.4f}", file=sys.stderr)

    # retrain on all data
    mean_full = X.mean(axis=0).astype(np.float32)
    std_full = X.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    rng = np.random.default_rng(SEED)
    final_model = train_model(X, y, X, y, mean_full, std_full, *best_cfg, EPOCHS_FULL, rng)

    # export weights
    W_conv, b_conv, W_lin, b_lin = final_model.get_weights()
    H, K = best_cfg[0], best_cfg[1]
    magic, d, C = 0x434E4E31, 64, 2
    expected = 16 + 4 * (d + d + H * K + H + H * C + C)
    header = struct.pack("<5i", magic, d, H, K, C)
    body = (mean_full.tobytes() + std_full.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() + b_lin.astype("<f4").tobytes())
    assert len(header) + len(body) == expected
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d=64, H, K, C=2
 *   float32 mean[d], std[d]
 *   float32 W_conv[H][K], b_conv[H]
 *   float32 W_lin[H][C], b_lin[C]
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || H <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (d + d + H * K + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + H * K;
    const float *W_lin = b_conv + H;
    const float *b_lin = W_lin + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inorm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * H * sizeof(float));
    float *pool = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++)
            inorm[j] = (xi[j] - mean[j]) / std[j];

        // convolution + ReLU
        int pad = K / 2;
        for (int h = 0; h < H; h++) {
            const float *w = W_conv + h * K;
            float bias = b_conv[h];
            for (int p = 0; p < d; p++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = p - pad + kk;
                    if (idx >= 0 && idx < d) sum += inorm[idx] * w[kk];
                }
                conv_out[p * H + h] = sum > 0 ? sum : 0;
            }
        }

        // global max-pool
        for (int h = 0; h < H; h++) {
            float mx = conv_out[h];
            for (int p = 1; p < d; p++) {
                float v = conv_out[p * H + h];
                if (v > mx) mx = v;
            }
            pool[h] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int h = 0; h < H; h++) sum += pool[h] * W_lin[h * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```