```hypothesis
Family: label-poly2 (degree-2 polynomial features + linear classification).  
Why: 8×8 digit pixels have strong local interactions (strokes, curves) that a linear model misses; explicit pairwise terms capture this at O(d²C) inference cost (≈20k FLOPs), far cheaper than MLPs or GBDTs.  
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or Ir/item ≥ 20000 (label-mlp16 territory).
```

```python
"""label-poly2: degree-2 polynomial (linear + quadratic + pairwise interactions) with L2-regularized linear classification.
Train: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weight format (little-endian):
  int32 magic=0x504F4C59, d, C, deg=2
  float32 mean[d], std[d]
  float32 W_lin[d][C], W_quad[d][C], W_inter[n_pairs][C], bias[C]
where n_pairs = d*(d-1)//2, pairs ordered (i,j) with 0<=i<j<d."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C59  # 'POLY'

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
    d, C = X.shape[1], card["classes"]
    n_pairs = d * (d - 1) // 2

    # standardize per feature
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Z = (Xf - mean) / std  # (n, d)

    # precompute pair indices for interaction features
    idx_i, idx_j = np.triu_indices(d, 1)  # shape (n_pairs,)

    rng = np.random.default_rng(SEED)
    # Xavier init for each component
    W_lin  = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    W_quad = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    W_inter = (rng.uniform(-1, 1, (n_pairs, C)) * math.sqrt(6.0 / n_pairs)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [W_lin, W_quad, W_inter, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    def softmax_grad(scores, yy):
        scores -= scores.max(axis=1, keepdims=True)
        P = np.exp(scores, dtype=np.float32)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx].astype(np.float32)      # (B, d)
            zz = z * z                          # (B, d)
            zi = z[:, idx_i]                    # (B, n_pairs)
            zj = z[:, idx_j]                    # (B, n_pairs)
            z_inter = zi * zj                   # (B, n_pairs)
            yy = y[idx]

            # forward
            scores = (z @ W_lin + zz @ W_quad + z_inter @ W_inter + bias).astype(np.float32)
            g = softmax_grad(scores, yy)        # (B, C)

            # gradients
            gW_lin  = z.T @ g + L2 * W_lin
            gW_quad = zz.T @ g + L2 * W_quad
            gW_inter = z_inter.T @ g + L2 * W_inter
            gbias = g.sum(axis=0)
            grads = [gW_lin, gW_quad, gW_inter, gbias]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, d, C, 2)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += W_quad.astype("<f4").tobytes()
    out += W_inter.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0..9).
 * Weight format (little-endian):
 *   int32 magic=0x504F4C59, d, C, deg=2
 *   float32 mean[d], std[d]
 *   float32 W_lin[d][C], W_quad[d][C], W_inter[n_pairs][C], bias[C]
 *   n_pairs = d*(d-1)/2, pairs (i,j) with 0<=i<j<d.
 */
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
    if (nw < 16 || hd[0] != 0x504F4C59) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], deg = hd[3];
    if (deg != 2 || C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad header\n"); return 3; }
    int n_pairs = d * (d - 1) / 2;
    long expected = 16L + (long)d * 4 * 2 + (long)d * C * 4 * 2 + (long)n_pairs * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W_lin  = std + d;
    const float *W_quad = W_lin + (long)d * C;
    const float *W_inter = W_quad + (long)d * C;
    const float *bias = W_inter + (long)n_pairs * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);
    int *idx_i = malloc(sizeof(int) * n_pairs);
    int *idx_j = malloc(sizeof(int) * n_pairs);
    int p = 0;
    for (int i = 0; i < d; i++)
        for (int j = i + 1; j < d; j++) {
            idx_i[p] = i; idx_j[p] = j; p++;
        }

    for (long rec = 0; rec < N; rec++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", rec, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        for (int i = 0; i < d; i++) {
            float zi = (xi[i] - mean[i]) / std[i];
            for (int c = 0; c < C; c++) {
                scores[c] += zi * W_lin[(long)i * C + c];
                scores[c] += zi * zi * W_quad[(long)i * C + c];
            }
        }
        for (int pair = 0; pair < n_pairs; pair++) {
            float zij = z[idx_i[pair]] * z[idx_j[pair]];
            for (int c = 0; c < C; c++)
                scores[c] += zij * W_inter[(long)pair * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```