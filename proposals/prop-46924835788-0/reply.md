```hypothesis
Family: label-poly2 (polynomial degree-2 logistic regression).
Why: The optdigits pixels are ordinal and likely have pairwise interactions (e.g., strokes). A quadratic expansion captures curvature while staying linear in the expanded space, so inference is a single matrix multiply after computing ~2k products. It should beat label-linear (0.9613) and approach label-mlp16 (0.9770) at moderate cost (≈20k ops/item). If dev accuracy ≤ 0.965, the expansion adds insufficient non-linearity.
```

```python
import json
import math
import struct
import sys

import numpy as np

SEED = 1
LR = 3e-3
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000
L2_CANDIDATES = [1e-5, 1e-4, 1e-3, 1e-2]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def expand_features(Z):
    n, d = Z.shape
    quad_count = d * (d + 1) // 2
    Phi = np.empty((n, d + quad_count), dtype=np.float32)
    Phi[:, :d] = Z
    idx = d
    for i in range(d):
        for j in range(i, d):
            Phi[:, idx] = Z[:, i] * Z[:, j]
            idx += 1
    return Phi

def train_logistic(Phi, y, C, L2, rng, max_epochs, batch_size, lr):
    n, k = Phi.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    def softmax_grad(logits, y_idx):
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)
    epochs = min(max_epochs, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            phi_batch = Phi[idx]
            y_batch = y[idx]
            logits = phi_batch @ W + b
            g = softmax_grad(logits, y_batch)
            grad_W = phi_batch.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b

def evaluate(Phi, y, W, b):
    logits = Phi @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    tune_size = n // 5
    train_size = n - tune_size
    X_train, X_tune = X[:train_size], X[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]

    rng = np.random.default_rng(SEED)

    mean_train = X_train.mean(axis=0).astype(np.float64)
    std_train = X_train.std(axis=0).astype(np.float64)
    std_train[std_train == 0] = 1.0

    Z_train = ((X_train - mean_train) / std_train).astype(np.float32)
    Z_tune = ((X_tune - mean_train) / std_train).astype(np.float32)

    Phi_train = expand_features(Z_train)
    Phi_tune = expand_features(Z_tune)

    best_acc = -1.0
    best_L2 = L2_CANDIDATES[0]
    for L2 in L2_CANDIDATES:
        W, b = train_logistic(Phi_train, y_train, C, L2, rng, MAX_EPOCHS, BATCH, LR)
        acc = evaluate(Phi_tune, y_tune, W, b)
        if acc > best_acc:
            best_acc = acc
            best_L2 = L2

    mean_full = X.mean(axis=0).astype(np.float64)
    std_full = X.std(axis=0).astype(np.float64)
    std_full[std_full == 0] = 1.0
    Z_full = ((X - mean_full) / std_full).astype(np.float32)
    Phi_full = expand_features(Z_full)

    W_final, b_final = train_logistic(Phi_full, y, C, best_L2, rng, MAX_EPOCHS, BATCH, LR)

    magic = 0x504F4C32
    num_expanded = d + d * (d + 1) // 2
    header = struct.pack("<4i", magic, d, C, num_expanded)
    mean_bytes = mean_full.astype(np.float32).tobytes()
    std_bytes = std_full.astype(np.float32).tobytes()
    W_bytes = W_final.astype(np.float32).tobytes()
    b_bytes = b_final.astype(np.float32).tobytes()
    out = header + mean_bytes + std_bytes + W_bytes + b_bytes
    open(sys.argv[4], "wb").write(out)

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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], num_expanded = hd[3];
    if (d != 64 || C != 10 || num_expanded != d + d*(d+1)/2) {
        fprintf(stderr, "bad weights dimensions\n"); return 3;
    }
    long expected = 16 + 4L*d + 4L*d + 4L*num_expanded*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float *)(wbuf + 16);
    float *std = mean + d;
    float *W = std + d;
    float *b = W + (long)num_expanded * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * num_expanded);
    float *scores = malloc(sizeof(float) * C);
    if (!z || !phi || !scores) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }

        int idx = 0;
        for (int j = 0; j < d; j++) {
            phi[idx++] = z[j];
        }
        for (int i1 = 0; i1 < d; i1++) {
            for (int i2 = i1; i2 < d; i2++) {
                phi[idx++] = z[i1] * z[i2];
            }
        }
        if (idx != num_expanded) { fprintf(stderr, "expansion size mismatch\n"); exit(3); }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < num_expanded; f++) {
                sum += phi[f] * W[(long)f * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(z); free(phi); free(scores);
    free(wbuf);
    if (x) free(x);
    return 0;
}
```