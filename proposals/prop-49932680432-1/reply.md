```hypothesis
We propose a 1D convolutional network (label-conv1d) with a few filters (e.g., 8) and kernel size 3, followed by global average pooling and a linear layer. This model captures local temporal patterns (spikes, level shifts, frequency changes) better than a per-position linear model, while remaining extremely lightweight (few hundred parameters) and fast at inference (only a few hundred multiply-adds per item). If the dev accuracy does not exceed label-linear by at least 0.5% (absolute), the hypothesis fails.
```

```python
"""label-conv1d: 1D convolution + global average pooling + linear for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: input (64 bytes) -> /255.0 -> Conv1D (F filters, kernel K, valid, ReLU)
-> GlobalAvgPool -> Dense (2 classes). Trained with Adam, L2, minibatch 64.
Hyperparameters (F, K, lr, L2, epochs) chosen on last 20% of train (tuning split),
then retrained on all train. Weights exported as float32 binary."""
import json, math, struct, sys
import numpy as np

SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Hyperparameter grid for tuning split
GRID = {
    'F': [4, 8, 16],
    'K': [3, 5],
    'lr': [1e-3, 3e-3],
    'L2': [1e-4, 1e-5],
}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    """logits: (N, C), y: (N,) int. Returns dL/dlogits (N, C)."""
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N


class Conv1DModel:
    def __init__(self, F, K, C=2, rng=None):
        self.F = F
        self.K = K
        self.C = C
        self.T = 64 - K + 1  # conv output length
        if rng is None:
            rng = np.random.default_rng(SEED)
        # He initialization for ReLU
        self.W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
        self.b_conv = np.zeros(F, np.float32)
        self.W_dense = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
        self.b_dense = np.zeros(C, np.float32)

    def forward(self, x):
        """x: (N, 64) float32 in [0,1]. Returns logits (N, C) and cache for backward."""
        N = x.shape[0]
        # Conv1D valid: (N, T, F)
        z = np.zeros((N, self.T, self.F), np.float32)
        for f in range(self.F):
            w = self.W_conv[f]
            for t in range(self.T):
                z[:, t, f] = np.dot(x[:, t:t+self.K], w) + self.b_conv[f]
        a = np.maximum(z, 0)  # ReLU
        p = a.mean(axis=1)    # Global average pooling (N, F)
        logits = p @ self.W_dense + self.b_dense  # (N, C)
        cache = (x, z, a, p)
        return logits, cache

    def backward(self, cache, dlogits, L2):
        """dlogits: (N, C). Returns grads dict."""
        x, z, a, p = cache
        N = x.shape[0]
        # Dense gradients
        dW_dense = p.T @ dlogits + L2 * self.W_dense
        db_dense = dlogits.sum(axis=0)
        # Pooling gradients: dL/dp = dlogits @ W_dense^T
        dp = dlogits @ self.W_dense.T  # (N, F)
        # Average pooling: dL/da = dp / T broadcast over time
        da = dp[:, np.newaxis, :] / self.T  # (N, T, F)
        # ReLU gradient
        dz = da * (z > 0)
        # Conv gradients
        dW_conv = np.zeros_like(self.W_conv)
        db_conv = np.zeros_like(self.b_conv)
        for f in range(self.F):
            db_conv[f] = dz[:, :, f].sum()
            for k in range(self.K):
                # x[:, t+k] for each t
                # sum over n and t: dz[n, t, f] * x[n, t+k]
                dW_conv[f, k] = np.sum(dz[:, :, f] * x[:, k:k+self.T])
            dW_conv[f] += L2 * self.W_conv[f]
        return dW_conv, db_conv, dW_dense, db_dense

    def update(self, grads, lr, state, t):
        """Adam update. state = [(m, v) for each param]."""
        params = [self.W_conv, self.b_conv, self.W_dense, self.b_dense]
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def get_weights_bytes(self):
        """Pack weights for infer.c: magic, d, K, F, C, then arrays."""
        magic = 0x434E5631  # 'CNV1'
        header = struct.pack("<5i", magic, 64, self.K, self.F, self.C)
        body = (self.W_conv.astype("<f4").tobytes() +
                self.b_conv.astype("<f4").tobytes() +
                self.W_dense.astype("<f4").tobytes() +
                self.b_dense.astype("<f4").tobytes())
        return header + body


def train_model(X, y, F, K, lr, L2, epochs, rng):
    n = X.shape[0]
    model = Conv1DModel(F, K, rng=rng)
    params = [model.W_conv, model.b_conv, model.W_dense, model.b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx] / 255.0
            y_batch = y[idx]
            logits, cache = model.forward(x_batch)
            dlogits = softmax_cross_entropy_grad(logits, y_batch)
            grads = model.backward(cache, dlogits, L2)
            t += 1
            model.update(grads, lr, state, t)
    return model


def evaluate(model, X, y):
    x = X / 255.0
    logits, _ = model.forward(x)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X.shape[1] == 64

    rng = np.random.default_rng(SEED)
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    best_acc = -1
    best_hp = None
    best_model = None
    print("Tuning on split...", file=sys.stderr)
    for F in GRID['F']:
        for K in GRID['K']:
            for lr in GRID['lr']:
                for L2 in GRID['L2']:
                    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))
                    model = train_model(X_train, y_train, F, K, lr, L2, epochs, rng)
                    acc = evaluate(model, X_tune, y_tune)
                    print(f"F={F} K={K} lr={lr} L2={L2} -> tune acc={acc:.4f}", file=sys.stderr)
                    if acc > best_acc:
                        best_acc = acc
                        best_hp = (F, K, lr, L2)
                        best_model = model
    print(f"Best: F={best_hp[0]} K={best_hp[1]} lr={best_hp[2]} L2={best_hp[3]} acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full train set
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    final_model = train_model(X, y, *best_hp, epochs, rng)
    # Write weights
    with open(sys.argv[4], "wb") as f:
        f.write(final_model.get_weights_bytes())


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1).
 * Weights format: magic 0x434E5631, int32 d=64, K, F, C=2,
 * float32 W_conv[F][K], b_conv[F], W_dense[F][C], b_dense[C]. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int T = d - K + 1;
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + F * K;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * F * T);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [0,1]
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = xi[j] / 255.0f;

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float bias = b_conv[f];
            for (int t = 0; t < T; t++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) sum += xf[t + kk] * w[kk];
                conv_out[f * T + t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < T; t++) sum += conv_out[f * T + t];
            pool[f] = sum / T;
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_dense[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```