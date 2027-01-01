```hypothesis
Factorization Machine with linear top layer (label-fm). The 64 ordinal pixel features have strong local correlations; a low-rank FM captures pairwise interactions with only O(d*k) extra parameters (k=4). This adds minimal inference cost over a linear model while modeling non-linearities. Expected to beat label-gbdt (0.9791) at lower instruction count, or match label-mlp2l (0.9864) more cheaply. Failure if dev accuracy < 0.975 or instructions > 20k/item.
```
```python
"""Factorization Machine + linear layer for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses k in {2,4,8} on tuning split (last 20%),
then trains on all data. Exports float32 weights: magic 0x464D3100, d, k, C;
mean[d], std[d], W1[d*C], W2[k*C], V[d*k], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K_CHOICES = [2, 4, 8]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_grad(logits, y):
    """Return gradient of cross-entropy w.r.t logits (n, C)."""
    n = logits.shape[0]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n


def compute_phi(X, V):
    """X: (n, d), V: (d, k) -> phi: (n, k) where phi_f = (X V)_f^2 - (X^2) (V^2)_f"""
    Z = X @ V                    # (n, k)
    X2 = X * X
    V2 = V * V
    phi = Z * Z - X2 @ V2
    return phi


def forward(X, W1, W2, V, b):
    phi = compute_phi(X, V)
    return X @ W1 + phi @ W2 + b


def train_model(X, y, C, k, rng, n_epochs):
    n, d = X.shape
    W1 = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    W2 = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    V  = (rng.uniform(-1, 1, (d, k)) * math.sqrt(6.0 / d)).astype(np.float32)
    b  = np.zeros(C, np.float32)
    params = [W1, W2, V, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            phi = compute_phi(xb, V)
            logits = xb @ W1 + phi @ W2 + b
            g = softmax_grad(logits, yb)                    # (batch, C)
            # gradients
            gW1 = xb.T @ g + L2 * W1
            gW2 = phi.T @ g + L2 * W2
            gb = g.sum(axis=0)
            # d phi / d V = 2 * (X.T @ (Z * gW2_sum?) ) ... need chain rule
            # dL/dV = X.T @ ( (2*Z) * (g @ W2.T) ) - 2 * (X^2).T @ (V * (g @ W2.T))
            # where (g @ W2.T) is (batch, k)
            g_phi = g @ W2.T                                # (batch, k)
            Z = xb @ V
            term1 = 2.0 * (xb.T @ (Z * g_phi))
            term2 = 2.0 * ((xb * xb).T @ (V * g_phi))
            gV = term1 - term2 + L2 * V
            grads = [gW1, gW2, gV, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W1, W2, V, b


def evaluate(X, y, W1, W2, V, b):
    logits = forward(X, W1, W2, V, b)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # split for tuning (last 20%)
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # normalize on training portion
    mu = X_tr.mean(axis=0).astype(np.float64)
    sd = X_tr.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    X_tr_n = ((X_tr - mu) / sd).astype(np.float32)
    X_val_n = ((X_val - mu) / sd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    best_k, best_acc = 4, -1.0
    for k in K_CHOICES:
        n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
        W1, W2, V, b = train_model(X_tr_n, y_tr, C, k, rng, n_epochs)
        acc = evaluate(X_val_n, y_val, W1, W2, V, b)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # retrain on all data with best_k
    mu_all = X.mean(axis=0).astype(np.float64)
    sd_all = X.std(axis=0).astype(np.float64)
    sd_all[sd_all == 0] = 1.0
    X_all_n = ((X - mu_all) / sd_all).astype(np.float32)
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W1, W2, V, b = train_model(X_all_n, y, C, best_k, rng, n_epochs)

    # pack weights: magic, d, k, C; then mean, std, W1, W2, V, b (all float32)
    magic = 0x464D3100  # "FM1\0"
    out = struct.pack("<4I", magic, d, best_k, C)
    out += mu_all.astype("<f4").tobytes()
    out += sd_all.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine + linear layer for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class index. */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = (int)hd[1], k = (int)hd[2], C = (int)hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 16 + 4L * (2L * d + (long)d * C + (long)k * C + (long)d * k + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *W1   = p; p += (long)d * C;
    const float *W2   = p; p += (long)k * C;
    const float *V    = p; p += (long)d * k;
    const float *b    = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *z  = malloc(sizeof(float) * k);
    float *phi = malloc(sizeof(float) * k);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }
        // compute z = xn @ V
        for (int f = 0; f < k; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += xn[j] * V[(long)j * k + f];
            z[f] = sum;
        }
        // compute phi_f = z_f^2 - sum_j xn_j^2 * V_{j,f}^2
        for (int f = 0; f < k; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = V[(long)j * k + f];
                sum += xn[j] * xn[j] * v * v;
            }
            phi[f] = z[f] * z[f] - sum;
        }
        // scores = b + xn @ W1 + phi @ W2
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *w = W1 + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += xn[j] * w[c];
        }
        for (int f = 0; f < k; f++) {
            const float *w = W2 + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += phi[f] * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```