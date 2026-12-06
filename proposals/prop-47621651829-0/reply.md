```hypothesis
Family: label-poly2 (polynomial logistic regression, degree 2).  
Why: The 64 ordinal pixels (0..16) have strong local interactions (strokes, loops) that a linear model misses. Adding all 2080 pairwise products (plus the 64 linear terms) captures these interactions while keeping the model a simple linear classifier on 2144 features. Training is fast (Adam on 2867×2144) and inference is ~21k multiply-adds per item, far cheaper than kNN or GBDT.  
Failure signal: If dev accuracy ≤ 0.9613 (label-linear) or CPU cost exceeds label-linear by >2×, the hypothesis fails.
```

```python
"""Polynomial logistic regression (degree 2) for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x504F4C32, d, C, nfeat; float32 mean[d], std[d], W[C][nfeat], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def poly_features(X, d):
    """X: (n, d) float32 normalized. Returns (n, d + d*(d+1)//2) float32."""
    n = X.shape[0]
    nfeat = d + d * (d + 1) // 2
    Phi = np.empty((n, nfeat), dtype=np.float32)
    Phi[:, :d] = X
    col = d
    for i in range(d):
        for j in range(i, d):
            Phi[:, col] = X[:, i] * X[:, j]
            col += 1
    return Phi


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X_bytes.shape[1]
    C = card["classes"]
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Normalize per feature (ordinal z-score)
    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std

    # Polynomial expansion
    Phi = poly_features(X_norm.astype(np.float32), d)
    nfeat = Phi.shape[1]

    # Initialize weights
    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi, yy = Phi[idx], y[idx]

            # Softmax gradient
            scores = phi @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)

            # Gradients with L2
            gW = phi.T @ grad + L2 * W
            gb = grad.sum(axis=0)

            t += 1
            for i, (p, gr) in enumerate(zip(params, [gW, gb])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x504F4C32  # "POL2"
    nfeat = d + d * (d + 1) // 2
    header = struct.pack("<4i", magic, d, C, nfeat)
    # Store mean, std as float32
    mean32 = mean.astype(np.float32)
    std32 = std.astype(np.float32)
    # Store W as C x nfeat (row-major per class) for cache-friendly inference
    W_out = W.T.astype(np.float32)  # (C, nfeat)
    b_out = b.astype(np.float32)
    out = header + mean32.tobytes() + std32.tobytes() + W_out.tobytes() + b_out.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Polynomial logistic regression (degree 2) inference.
 * ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0..9). */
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
    int d = hd[1], C = hd[2], nfeat = hd[3];
    if (d != 64 || C != 10 || nfeat != 64 + 64*65/2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L*d*2 + 4L*C*nfeat + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W = std + d;           // [C][nfeat]
    const float *b = W + (long)C * nfeat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and store linear terms
        for (int j = 0; j < d; j++) {
            feat[j] = (xi[j] - mean[j]) / std[j];
        }
        // Pairwise products
        int idx = d;
        for (int u = 0; u < d; u++) {
            float fu = feat[u];
            for (int v = u; v < d; v++) {
                feat[idx++] = fu * feat[v];
            }
        }
        // Compute scores per class
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *Wc = W + (long)c * nfeat;
            for (int f = 0; f < nfeat; f++) {
                sum += feat[f] * Wc[f];
            }
            scores[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(feat); free(scores);
    return 0;
}
```