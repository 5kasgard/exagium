```hypothesis
Family: label-poly2 (degree-2 polynomial logistic regression).  
Why: The 8×8 optdigits pixels have strong local correlations (strokes, loops) that a linear model misses. Adding all pairwise interactions (≈2k features) captures these while staying convex and fast to train/infer.  
Failure signal: dev accuracy ≤ 0.962 (no meaningful gain over label-linear's 0.9613).
```

```python
"""label-poly2: degree-2 polynomial logistic regression for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Expands each normalized ordinal feature with all pairwise products (i≤j) plus a constant 1.
Trains with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Exports: magic 0x504F4C32, d, C, num_features, mean[d], std[d], W[num_features*C] (float32)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C32  # "POL2"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    # Per-feature mean/std (ordinal only, all are ordinal per card)
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # normalized, shape (n, d)

    # Build expanded feature matrix: [1, x0..x63, x0*x0, x0*x1, ..., x63*x63]
    num_lin = d
    num_quad = d * (d + 1) // 2
    num_feat = 1 + num_lin + num_quad  # 2145 for d=64
    Z = np.empty((n, num_feat), dtype=np.float32)
    Z[:, 0] = 1.0
    Z[:, 1:1+num_lin] = Xn.astype(np.float32)
    col = 1 + num_lin
    for i in range(d):
        for j in range(i, d):
            Z[:, col] = Xn[:, i] * Xn[:, j]
            col += 1
    assert col == num_feat

    # Initialize weights (num_feat, C)
    rng = np.random.default_rng(SEED)
    scale = math.sqrt(6.0 / num_feat)
    W = (rng.uniform(-1, 1, (num_feat, C)) * scale).astype(np.float32)

    # Adam state
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W
            g = softmax_grad(logits, yy)          # (batch, C)
            grad = z.T @ g + L2 * W                # (num_feat, C)
            t += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights file
    # header: magic, d, C, num_feat (4 int32)
    # then mean[d], std[d] (float32 each)
    # then W[num_feat * C] (float32, row-major)
    out = struct.pack("<4i", MAGIC, d, C, num_feat)
    out += mean.astype(np.float32).tobytes()
    out += std.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-poly2 infer: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class (argmax).
 * Weights format: magic(0x504F4C32), d, C, num_feat (int32 each),
 *   mean[d] (float), std[d] (float), W[num_feat*C] (float, row-major). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wb;
    if (nw < 16 || hdr[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], C = hdr[2], num_feat = hdr[3];
    if (d != 64 || C != 10 || num_feat != 2145) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + (long)d * 4 * 2 + (long)num_feat * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hdr + 4);
    const float *std  = mean + d;
    const float *W    = std + d;  // row-major: W[feat * C + class]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * num_feat);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Build expanded features
        feat[0] = 1.0f;
        for (int j = 0; j < d; j++) feat[1 + j] = xn[j];
        int idx = 1 + d;
        for (int u = 0; u < d; u++) {
            for (int v = u; v < d; v++) {
                feat[idx++] = xn[u] * xn[v];
            }
        }
        // Compute scores
        for (int c = 0; c < C; c++) score[c] = 0.0f;
        for (int f = 0; f < num_feat; f++) {
            float w = feat[f];
            const float *wrow = W + (long)f * C;
            for (int c = 0; c < C; c++) score[c] += w * wrow[c];
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```