```hypothesis
Family: label-poly2 (degree-2 polynomial logistic regression). The 8x8 optdigits pixels have strong pairwise interactions (strokes, curves) that a linear model misses. Expanding to all 2144 monomials (64 linear + 2080 quadratic) captures this non-linearity while staying a convex problem trainable with the same Adam routine as label-linear. Inference computes the polynomial features on the fly with ~21k multiply-adds per item, still far cheaper than k-NN or GBDT. If dev accuracy does not exceed label-linear's 0.9613, the family fails its purpose.
```

```python
"""label-poly2: degree-2 polynomial logistic regression for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x504F4C32, d, C, num_features; float32 means[d], stds[d],
weights[num_features*C] (row-major), biases[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-pixel normalization
    rng = np.random.default_rng(SEED)
    Xf = X.astype(np.float64)
    means = Xf.mean(axis=0)
    stds = Xf.std(axis=0)
    stds[stds == 0] = 1.0
    Xn = (Xf - means) / stds

    # build polynomial features: linear + all pairwise products (i<=j)
    num_features = d + d * (d + 1) // 2
    Z = np.empty((n, num_features), dtype=np.float32)
    Z[:, :d] = Xn.astype(np.float32)
    feat_idx = d
    for i in range(d):
        for j in range(i, d):
            Z[:, feat_idx] = Xn[:, i] * Xn[:, j]
            feat_idx += 1

    # initialize weights
    W = (rng.uniform(-1, 1, (num_features, C)) * math.sqrt(6.0 / num_features)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights file
    magic = 0x504F4C32  # "POL2"
    header = struct.pack("<4i", magic, d, C, num_features)
    means_arr = means.astype("<f4")
    stds_arr = stds.astype("<f4")
    W_arr = W.astype("<f4")
    b_arr = b.astype("<f4")
    out = header + means_arr.tobytes() + stds_arr.tobytes() + W_arr.tobytes() + b_arr.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output record: 1 byte class.
 * Weights format: magic 0x504F4C32, int32 d, C, num_features;
 * float32 means[d], stds[d], weights[num_features*C] (row-major), biases[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x504F4C32) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], num_features = hd[3];
    if (d != 64 || C != 10 || num_features != 2144) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * (2 * d + (long)num_features * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *means = (const float *)(hd + 4);
    const float *stds = means + d;
    const float *weights = stds + d;
    const float *biases = weights + (long)num_features * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - means[j]) / stds[j];
        for (int c = 0; c < C; c++) scores[c] = biases[c];

        // linear features
        for (int j = 0; j < d; j++) {
            float val = norm[j];
            const float *w = weights + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += val * w[c];
        }
        // pairwise features
        int feat_idx = d;
        for (int i1 = 0; i1 < d; i1++) {
            for (int i2 = i1; i2 < d; i2++) {
                float val = norm[i1] * norm[i2];
                const float *w = weights + (long)feat_idx * C;
                for (int c = 0; c < C; c++) scores[c] += val * w[c];
                feat_idx++;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```