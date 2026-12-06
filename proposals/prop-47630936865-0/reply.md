```hypothesis
Family: label-poly2 (degree-2 polynomial logistic regression on z-scored pixels).
Why: Optdigits pixels have local correlations; pairwise products capture stroke intersections and curvatures that linear models miss, while staying far cheaper than trees or kNN.
Failure: If dev accuracy ≤ 0.9613 (label-linear) or CPU cost exceeds label-mlp16, the family does not justify its complexity.
```

```python
"""Polynomial (degree 2) logistic regression for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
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
    d = card["input"]["bytes"]
    C = card["classes"]
    # all features are ordinal per card
    rng = np.random.default_rng(SEED)

    # compute mean and std per feature
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    # normalize
    Znorm = (Xf - mean) / std  # (n, d)

    # generate polynomial features: linear + quadratic (i<=j)
    n = Znorm.shape[0]
    D = d + d * (d + 1) // 2
    Z = np.empty((n, D), dtype=np.float32)
    Z[:, :d] = Znorm.astype(np.float32)
    col = d
    for i in range(d):
        for j in range(i, d):
            Z[:, col] = Znorm[:, i] * Znorm[:, j]
            col += 1

    # initialize weights
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            g = softmax_grad(scores, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # save weights
    # header: magic, d, C, D
    header = struct.pack("<4i", MAGIC, d, C, D)
    mean_bytes = mean.astype("<f4").tobytes()
    std_bytes = std.astype("<f4").tobytes()
    W_bytes = W.astype("<f4").tobytes()  # shape (D, C) column-major? we save row-major (D, C) but infer expects (C, D) row-major? We'll save as (C, D) for infer simplicity.
    # Actually we have W (D, C). We'll transpose to (C, D) for infer.
    W_t = W.T.astype("<f4").tobytes()
    b_bytes = b.astype("<f4").tobytes()
    out = header + mean_bytes + std_bytes + W_t + b_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Polynomial (degree 2) logistic regression inference.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (pixels). Output: 1 byte class. */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], D = hd[3];
    if (d <= 0 || C <= 0 || D != d + d*(d+1)/2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L*d + 4L*d + 4L*C*D + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W = std + d;           // shape (C, D) row-major
    const float *b = W + (long)C * D;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // compute scores = b + linear + quadratic
        for (int c = 0; c < C; c++) scores[c] = b[c];

        // linear part
        for (int j = 0; j < d; j++) {
            float v = norm[j];
            for (int c = 0; c < C; c++) scores[c] += v * W[(long)c * D + j];
        }

        // quadratic part (i<=j)
        int idx = d;
        for (int i1 = 0; i1 < d; i1++) {
            for (int j1 = i1; j1 < d; j1++) {
                float v = norm[i1] * norm[j1];
                for (int c = 0; c < C; c++) scores[c] += v * W[(long)c * D + idx];
                idx++;
            }
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(norm); free(scores); free(wb); if (x) free(x);
    return 0;
}
```