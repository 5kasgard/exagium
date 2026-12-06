```hypothesis
Family: label-poly2 (degree-2 polynomial logistic regression).  
Why: Optdigits pixels have strong pairwise interactions (strokes, loops) that a linear model misses; a full quadratic expansion captures these while staying convex and fast.  
Failure sign: If dev accuracy ≤ 0.9613 (label-linear) or inference cost exceeds label-mlp16, the family does not justify its complexity.
```

```python
"""label-poly2: degree-2 polynomial logistic regression for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Tunes LR and L2 on last 20% of train.in (file order), then retrains on all data.
Exports: magic, d, n_feat, C, mean[d], std[d], W[n_feat][C] (float32, row-major)."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
GRID_LR = [1e-3, 3e-3, 1e-2]
GRID_L2 = [1e-4, 1e-3, 1e-2]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def poly_feats(Z):  # Z: (n, d) standardized
    n, d = Z.shape
    n_feat = 1 + d + d * (d + 1) // 2
    Phi = np.empty((n, n_feat), dtype=np.float32)
    Phi[:, 0] = 1.0
    Phi[:, 1:1 + d] = Z
    idx = 1 + d
    for i in range(d):
        for j in range(i, d):
            Phi[:, idx] = Z[:, i] * Z[:, j]
            idx += 1
    return Phi


def softmax_grad(logits, y):  # logits (n, C), y (n,)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def train_phi(Phi, y, C, lr, l2, epochs, rng):
    n, n_feat = Phi.shape
    W = (rng.uniform(-1, 1, (n_feat, C)) * math.sqrt(6.0 / n_feat)).astype(np.float32)
    m = np.zeros_like(W); v = np.zeros_like(W)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = Phi[idx], y[idx]
            logits = Xb @ W
            G = softmax_grad(logits, yb)  # (b, C)
            grad = Xb.T @ G + l2 * W      # (n_feat, C)
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W


def accuracy(Phi, y, W):
    logits = Phi @ W
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    # standardization on training split
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    Z_tr = (X_tr - mean) / std
    Z_tune = (X_tune - mean) / std

    Phi_tr = poly_feats(Z_tr)
    Phi_tune = poly_feats(Z_tune)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))

    best_acc = -1.0
    best_lr = GRID_LR[0]
    best_l2 = GRID_L2[0]
    for lr in GRID_LR:
        for l2 in GRID_L2:
            W = train_phi(Phi_tr, y_tr, C, lr, l2, epochs, rng)
            acc = accuracy(Phi_tune, y_tune, W)
            if acc > best_acc:
                best_acc = acc
                best_lr, best_l2 = lr, l2

    # retrain on all data
    Z_all = (X - mean) / std
    Phi_all = poly_feats(Z_all)
    W_final = train_phi(Phi_all, y, C, best_lr, best_l2, epochs, rng)

    n_feat = Phi_all.shape[1]
    magic = 0x504F4C32  # "POL2"
    header = struct.pack("<4i", magic, d, n_feat, C)
    body = mean.tobytes() + std.tobytes() + W_final.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output: one byte class (0..9).
 * Weights format: magic(0x504F4C32), d, n_feat, C; mean[d], std[d], W[n_feat][C] (float32, row-major). */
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
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_feat = hd[2], C = hd[3];
    if (d != 64 || C != 10 || n_feat != 1 + d + d * (d + 1) / 2) {
        fprintf(stderr, "bad dimensions\n"); return 3;
    }
    long expected = 16 + 4L * (2 * d + (long)n_feat * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W = std + d;  // row-major: W[f * C + c]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *z = malloc(d * sizeof(float));
    float *phi = malloc(n_feat * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];

        phi[0] = 1.0f;
        for (int j = 0; j < d; j++) phi[1 + j] = z[j];
        int idx = 1 + d;
        for (int i1 = 0; i1 < d; i1++) {
            for (int i2 = i1; i2 < d; i2++) {
                phi[idx++] = z[i1] * z[i2];
            }
        }

        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int f = 0; f < n_feat; f++) {
            float ph = phi[f];
            const float *wf = W + f * C;
            for (int c = 0; c < C; c++) scores[c] += ph * wf[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```