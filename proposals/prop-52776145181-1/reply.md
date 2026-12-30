```hypothesis
Family: label-cnn1d — a tiny 1D CNN (8 filters, kernel 5) with global average pooling and a linear head.  
Why: The anomalies (spike, level shift, frequency change) create local temporal signatures that a linear model on z-scored bytes cannot capture well. A width-5 convolution sees 5-sample neighborhoods, ReLU isolates directional changes, and global pooling summarizes the whole 64-sample window. The model has ~200 parameters, so it trains fast and infer.c does ~3k FLOPs/item.  
Failure signal: If dev accuracy ≤ label-linear, the anomalies are not locally separable or the linear sufficient statistics (mean, variance, autocorrelation) already saturate the task.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic=0x434E4E31, d, F, K, C
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 lin_w[F][C], lin_b[C]
Hyperparameters (F, K, lr, epochs) chosen on last 20% of train.in (tuning split),
then retrained on all train.in."""
import json, math, struct, sys

import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)

# Hyperparameter grid for tuning split
GRID = [
    {"F": 4, "K": 3, "lr": 3e-3, "epochs": 60},
    {"F": 8, "K": 3, "lr": 3e-3, "epochs": 60},
    {"F": 8, "K": 5, "lr": 3e-3, "epochs": 60},
    {"F": 16, "K": 5, "lr": 2e-3, "epochs": 80},
    {"F": 8, "K": 7, "lr": 2e-3, "epochs": 80},
]
BATCH = 64
L2 = 1e-4
VAL_FRAC = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, std):
    return (X - mean) / std


def conv1d(X, W, b):  # X: (n, d), W: (F, K), b: (F,) -> (n, d, F) with same padding
    n, d = X.shape
    F, K = W.shape
    pad = K // 2
    Xp = np.pad(X, ((0, 0), (pad, pad)), mode="constant")
    out = np.empty((n, d, F), dtype=np.float32)
    for f in range(F):
        for i in range(d):
            out[:, i, f] = (Xp[:, i:i + K] * W[f]).sum(axis=1) + b[f]
    return out


def forward(X, mean, std, conv_w, conv_b, lin_w, lin_b):
    Z = normalize(X, mean, std)  # (n, d)
    H = conv1d(Z, conv_w, conv_b)  # (n, d, F)
    H = np.maximum(H, 0)  # ReLU
    H = H.mean(axis=1)  # global average pooling -> (n, F)
    logits = H @ lin_w + lin_b  # (n, C)
    return logits, H


def loss_grad(logits, y):
    n = logits.shape[0]
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    return probs.astype(np.float32)


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def train_split(X, y, val_frac):
    n = X.shape[0]
    split = int(n * (1 - val_frac))
    return X[:split], y[:split], X[split:], y[split:]


def train_model(Xtr, ytr, Xval, yval, F, K, lr, epochs, d, C):
    # init
    conv_w = (RNG.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (RNG.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    mean = Xtr.mean(axis=0).astype(np.float32)
    std = Xtr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    ntr = Xtr.shape[0]
    for _ in range(epochs):
        order = RNG.permutation(ntr)
        for s in range(0, ntr, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xtr[idx], ytr[idx]
            logits, H = forward(xb, mean, std, conv_w, conv_b, lin_w, lin_b)
            g = loss_grad(logits, yb)  # (batch, C)

            # gradients
            g_lin_w = H.T @ g + L2 * lin_w
            g_lin_b = g.sum(axis=0)
            g_H = g @ lin_w.T  # (batch, F)
            g_H *= (H > 0)  # ReLU grad
            # conv gradients
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            batch, d, _ = H.shape
            pad = K // 2
            Z = normalize(xb, mean, std)
            Zp = np.pad(Z, ((0, 0), (pad, pad)), mode="constant")
            for f in range(F):
                for i in range(d):
                    g_conv_w[f] += (g_H[:, f, None] * Zp[:, i:i + K]).sum(axis=0)
                g_conv_b[f] = g_H[:, f].sum()
            g_conv_w += L2 * conv_w

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    val_logits, _ = forward(Xval, mean, std, conv_w, conv_b, lin_w, lin_b)
    val_acc = accuracy(val_logits, yval)
    return val_acc, (mean, std, conv_w, conv_b, lin_w, lin_b)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    Xtr, ytr, Xval, yval = train_split(X, y, VAL_FRAC)

    best_acc = -1.0
    best_cfg = None
    best_weights = None
    for cfg in GRID:
        acc, weights = train_model(Xtr, ytr, Xval, yval, cfg["F"], cfg["K"], cfg["lr"], cfg["epochs"], d, C)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_weights = weights
            print(f"New best: F={cfg['F']}, K={cfg['K']}, lr={cfg['lr']}, epochs={cfg['epochs']}, val_acc={acc:.4f}")

    # retrain on full data with best config
    print(f"Retraining on full data with best config: {best_cfg}")
    _, final_weights = train_model(X, y, Xval[:1], yval[:1], best_cfg["F"], best_cfg["K"], best_cfg["lr"], best_cfg["epochs"], d, C)
    mean, std, conv_w, conv_b, lin_w, lin_b = final_weights
    F, K = conv_w.shape

    # write weights.bin
    magic = 0x434E4E31  # "CNN1"
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)
    print(f"Saved weights: d={d}, F={F}, K={K}, C={C}, size={len(out)}")


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class index.
 * Weights layout (little-endian):
 *   int32 magic=0x434E4E31, d, F, K, C
 *   float32 mean[d], std[d]
 *   float32 conv_w[F][K], conv_b[F]
 *   float32 lin_w[F][C], lin_b[C] */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256 || F < 1 || K < 1 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 20 + (size_t)(d + d + F * K + F + F * C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (size_t)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *Z = malloc(sizeof(float) * d);
    float *H = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) Z[j] = (xi[j] - mean[j]) / std[j];

        // conv1d with same padding
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + (size_t)f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) sum += Z[idx] * wf[kk];
                }
                H[(size_t)t * F + f] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += H[(size_t)t * F + f];
            pooled[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[(size_t)f * C + c];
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