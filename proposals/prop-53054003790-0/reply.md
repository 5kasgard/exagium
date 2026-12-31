```hypothesis
Family "anomcnn": a tiny 1D CNN on per-position normalized bytes. The linear model (0.9695) cannot capture local temporal patterns like spikes or frequency changes. A 5-tap convolution with 8 filters adds only ~400 params and ~2k extra ops/item, enough to model these anomalies. If dev accuracy ≤0.97 or instructions/item >10000, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
H = 8          # number of filters
K = 5          # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
VALID_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_lookup(X):
    """X: (n, d) uint8 -> T: (d, 256) float32 normalized per position"""
    n, d = X.shape
    T = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        vals = X[:, j].astype(np.float64)
        mu, sd = vals.mean(), vals.std()
        if sd == 0:
            sd = 1.0
        T[j] = ((np.arange(256) - mu) / sd).astype(np.float32)
    return T

def apply_lookup(X, T):
    """X: (n, d) uint8 -> Z: (n, d) float32"""
    n, d = X.shape
    Z = np.empty((n, d), dtype=np.float32)
    for j in range(d):
        Z[:, j] = T[j, X[:, j]]
    return Z

def conv_forward(x, W, b):
    """x: (B, L), W: (H, K), b: (H) -> u: (B, L-K+1, H)"""
    B, L = x.shape
    H, K = W.shape
    out_len = L - K + 1
    u = np.zeros((B, out_len, H), dtype=np.float32)
    for h in range(H):
        for t in range(out_len):
            u[:, t, h] = np.dot(x[:, t:t+K], W[h]) + b[h]
    return u

def relu(u):
    return np.maximum(u, 0)

def avg_pool(a):
    """a: (B, T, H) -> p: (B, H)"""
    return a.mean(axis=1)

def linear_forward(p, W, b):
    """p: (B, H), W: (H, C), b: (C) -> s: (B, C)"""
    return p @ W + b

def softmax_cross_entropy_grad(s, y):
    """s: (B, C), y: (B,) -> g_s: (B, C)"""
    B = s.shape[0]
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    p[np.arange(B), y] -= 1.0
    return p / B

def train_model(Z, y, epochs, rng):
    n, d = Z.shape
    L = d
    out_len = L - K + 1
    C = 2
    # Initialize parameters
    W_conv = rng.normal(0, math.sqrt(2.0 / K), (H, K)).astype(np.float32)
    b_conv = np.zeros(H, dtype=np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b_fc = np.zeros(C, dtype=np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = Z[idx]
            yy = y[idx]
            # Forward
            u = conv_forward(x, W_conv, b_conv)          # (B, out_len, H)
            a = relu(u)
            p = avg_pool(a)                              # (B, H)
            s = linear_forward(p, W_fc, b_fc)            # (B, C)
            # Loss gradient
            g_s = softmax_cross_entropy_grad(s, yy)      # (B, C)
            # Backward
            g_p = g_s @ W_fc.T                           # (B, H)
            g_a = g_p[:, None, :] / out_len              # (B, 1, H) broadcast to (B, out_len, H)
            g_u = g_a * (u > 0)                          # (B, out_len, H)
            # Conv gradients
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for h in range(H):
                g_b_conv[h] = g_u[:, :, h].sum()
                for k in range(K):
                    g_W_conv[h, k] = np.sum(g_u[:, :, h] * x[:, k:k+out_len]) + L2 * W_conv[h, k]
            # FC gradients
            g_W_fc = p.T @ g_s + L2 * W_fc
            g_b_fc = g_s.sum(axis=0)
            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def evaluate(Z, y, params):
    W_conv, b_conv, W_fc, b_fc = params
    u = conv_forward(Z, W_conv, b_conv)
    a = relu(u)
    p = avg_pool(a)
    s = linear_forward(p, W_fc, b_fc)
    pred = s.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Split train / validation (last 20% for tuning)
    n = X.shape[0]
    n_val = int(n * VALID_FRAC)
    n_train = n - n_val
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]

    # Build lookup on training portion only
    T = build_lookup(X_train)
    Z_train = apply_lookup(X_train, T)
    Z_val = apply_lookup(X_val, T)

    # Quick training on 80% to validate settings (fixed here)
    print("Training on 80%...", file=sys.stderr)
    params = train_model(Z_train, y_train, epochs=MAX_EPOCHS//2, rng=rng)
    val_acc = evaluate(Z_val, y_val, params)
    print(f"Validation accuracy: {val_acc:.4f}", file=sys.stderr)

    # Retrain on full training set
    print("Retraining on 100%...", file=sys.stderr)
    Z_full = apply_lookup(X, T)
    params = train_model(Z_full, y, epochs=MAX_EPOCHS, rng=rng)

    # Write weights
    W_conv, b_conv, W_fc, b_fc = params
    # Header: magic, d, H, C, K
    magic = 0x414E4F4D  # 'ANOM'
    header = struct.pack("<5i", magic, d, H, C, K)
    # Data: T[d][256], W_conv[H][K], b_conv[H], W_fc[H][C], b_fc[C]
    data = b""
    data += T.astype("<f4").tobytes()
    data += W_conv.astype("<f4").tobytes()
    data += b_conv.astype("<f4").tobytes()
    data += W_fc.astype("<f4").tobytes()
    data += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + data)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    int out_len = d - K + 1;
    long expected = 20L + 4L * ((long)d * 256 + (long)H * K + H + (long)H * C + C);
    if (C < 1 || C > 256 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *W_conv = T + (long)d * 256;
    const float *b_conv = W_conv + (long)H * K;
    const float *W_fc = b_conv + H;
    const float *b_fc = W_fc + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * H * out_len);
    float *pool = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert bytes to normalized floats using lookup table T
        float xf[64];  // d <= 64
        for (int j = 0; j < d; j++) {
            xf[j] = T[(long)j * 256 + xi[j]];
        }

        // Convolution + ReLU
        for (int h = 0; h < H; h++) {
            const float *w = W_conv + (long)h * K;
            float b = b_conv[h];
            for (int t = 0; t < out_len; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += xf[t + kk] * w[kk];
                }
                conv_out[(long)h * out_len + t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int h = 0; h < H; h++) {
            float sum = 0.0f;
            for (int t = 0; t < out_len; t++) {
                sum += conv_out[(long)h * out_len + t];
            }
            pool[h] = sum / out_len;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int h = 0; h < H; h++) {
                sum += pool[h] * W_fc[(long)h * C + c];
            }
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```