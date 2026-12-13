```hypothesis
Propose "label-poly2": logistic regression on degree-2 polynomial features (pairwise products) of z-scored pixel counts.
Why: optdigits pixels are ordinal 0..16; digit shapes depend on pairwise correlations (strokes, loops) that a linear model misses.
A convex polynomial model adds only 2016 features (64 choose 2), stays deterministic, trains in seconds, and inference is a few
thousand FLOPs. If dev accuracy does not exceed label-linear's 0.9613, or if inference cost exceeds label-mlp16 without accuracy
gain, the family is not justified.
```

```python
"""label-poly2: polynomial degree-2 logistic regression for optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: magic 0x504F4C59, int32 d, C, degree; float32 mean[d], std[d], W[expanded_dim][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C59  # "POLY"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def expand(Z):
    """Z: (n, d) -> (n, d + d*(d-1)//2) with pairwise products i<j."""
    n, d = Z.shape
    pairs = d * (d - 1) // 2
    Z2 = np.empty((n, d + pairs), dtype=np.float32)
    Z2[:, :d] = Z
    col = d
    for i in range(d):
        for j in range(i + 1, d):
            Z2[:, col] = Z[:, i] * Z[:, j]
            col += 1
    return Z2


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    rng = np.random.default_rng(SEED)

    # z-score per feature
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    # polynomial expansion
    Z_exp = expand(Z)
    n, k = Z_exp.shape

    # logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_exp[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    pairs = d * (d - 1) // 2
    expanded_dim = d + pairs
    out = struct.pack("<4i", MAGIC, d, C, 2)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels 0..16). Output: 1 byte class 0..9.
 * Weight format: magic 0x504F4C59, int32 d, C, degree; float32 mean[d], std[d], W[expanded_dim][C], b[C]. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x504F4C59) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], degree = hd[3];
    if (d != 64 || C != 10 || degree != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int pairs = d * (d - 1) / 2;
    int expanded_dim = d + pairs;
    size_t expected = 16 + 2L * d * 4 + (long)expanded_dim * C * 4 + (long)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *b    = W + (long)expanded_dim * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *z = malloc(d * sizeof(float));
    float *zexp = malloc(expanded_dim * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];

        // expand: first d are z, then pairwise products i<j
        memcpy(zexp, z, d * sizeof(float));
        int col = d;
        for (int u = 0; u < d; u++) {
            for (int v = u + 1; v < d; v++) {
                zexp[col++] = z[u] * z[v];
            }
        }

        // linear layer
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < expanded_dim; f++) {
            float zf = zexp[f];
            if (zf == 0.0f) continue;
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += zf * wf[c];
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(z); free(zexp); free(scores);
    if (x) free(x); free(wb);
    return 0;
}
```