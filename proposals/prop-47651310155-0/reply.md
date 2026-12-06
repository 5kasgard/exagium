```hypothesis
Family: label-poly2 (degree-2 polynomial features + linear classifier). 
Why: Optdigits pixels have strong pairwise interactions (strokes, curves) that a linear model misses. A degree-2 polynomial captures these while staying a single linear layer at inference, so it should beat label-linear (0.9613) and approach label-mlp16 (0.9770) with similar or lower CPU cost (≈2144 multiply-adds per class vs. 1184 for MLP16). 
Failure signal: If dev accuracy ≤ 0.9613 or instructions/item exceed label-mlp16 by >20%, the polynomial expansion is not worth its cost.
```

```python
"""label-poly2: degree-2 polynomial features on normalized ordinal inputs, then linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x504F4C32, d, D, C; float32 mean[d], std[d], W[D*C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
L2_CANDIDATES = [1e-5, 1e-4, 1e-3, 1e-2]  # tuned on last 20% of train.in

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_poly(Z):
    """Z: (n, d) normalized features -> (n, D) with D = d + d*(d+1)/2"""
    n, d = Z.shape
    D = d + d * (d + 1) // 2
    Phi = np.empty((n, D), dtype=np.float32)
    Phi[:, :d] = Z
    col = d
    for i in range(d):
        for j in range(i, d):
            Phi[:, col] = Z[:, i] * Z[:, j]
            col += 1
    return Phi

def train_linear(Phi, y, C, L2, epochs, rng):
    n, D = Phi.shape
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [W, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Phi[idx], y[idx]
            # softmax gradient
            S = z @ W + bias
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            G = (P / len(yy)).astype(np.float32)
            grads = [z.T @ G + L2 * W, G.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, bias

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # Normalize ordinal features (all are ordinal)
    rng = np.random.default_rng(SEED)
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    Z = ((X - mean) / std).astype(np.float32)

    # Build polynomial features
    Phi = build_poly(Z)
    D = Phi.shape[1]

    # Tuning split: last 20% in file order
    tune_size = int(0.2 * n)
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    best_L2 = L2_CANDIDATES[0]
    best_acc = -1.0
    tune_epochs = min(50, MAX_EPOCHS)
    for L2 in L2_CANDIDATES:
        W, bias = train_linear(Phi[train_idx], y[train_idx], C, L2, tune_epochs, np.random.default_rng(SEED))
        # Evaluate on tuning split
        scores = Phi[tune_idx] @ W + bias
        pred = scores.argmax(axis=1)
        acc = (pred == y[tune_idx]).mean()
        if acc > best_acc:
            best_acc = acc
            best_L2 = L2

    # Final training on all data
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W, bias = train_linear(Phi, y, C, best_L2, epochs, np.random.default_rng(SEED))

    # Save weights
    magic = 0x504F4C32  # "POL2"
    out = struct.pack("<4i", magic, d, D, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class index. */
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
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * d + 4L * d + 4L * D * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *bias = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *phi  = malloc(sizeof(float) * D);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Build polynomial features: linear then pairwise products (i<=j)
        int idx = 0;
        for (int j = 0; j < d; j++) phi[idx++] = norm[j];
        for (int i = 0; i < d; i++) {
            for (int j = i; j < d; j++) {
                phi[idx++] = norm[i] * norm[j];
            }
        }
        if (idx != D) { fprintf(stderr, "feature count mismatch\n"); return 3; }

        // Compute scores
        for (int c = 0; c < C; c++) score[c] = bias[c];
        for (int k = 0; k < D; k++) {
            float phik = phi[k];
            const float *wk = W + (long)k * C;
            for (int c = 0; c < C; c++) score[c] += phik * wk[c];
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```