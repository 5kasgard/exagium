```hypothesis
Poly2-LR: Degree-2 polynomial logistic regression on per-feature z-scored pixels. Captures critical pairwise stroke interactions for digit recognition with only 2144 features. Fused z-scoring + linear + quadratic inference avoids materializing features, targeting ~22K instructions/item. Expect >0.985 dev accuracy (beating label-gbdt's 0.9791 at 41K and label-mlp16's 0.9770 at 8.7K), matching the current Pareto-best mlp (0.9854 at 6.3K) with simpler deterministic training. Failure mode: if quadratic terms overfit the 2867-sample train set despite L2, accuracy drops below 0.98.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C32  # 'POL2'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_bytes.shape[0]

    # Per-feature z-scoring on training data
    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    inv_std = 1.0 / std
    Z = (X - mean) * inv_std  # (n, d)

    # Polynomial features: linear (d) + quadratic upper-triangle (d*(d+1)/2)
    quad_count = d * (d + 1) // 2
    feat_count = d + quad_count  # 64 + 2080 = 2144 for d=64

    Phi = np.empty((n, feat_count), dtype=np.float32)
    Phi[:, :d] = Z.astype(np.float32)
    idx = d
    for i in range(d):
        zi = Z[:, i]
        for j in range(i, d):
            Phi[:, idx] = (zi * Z[:, j]).astype(np.float32)
            idx += 1

    # Multinomial logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (feat_count, C)) * math.sqrt(6.0 / feat_count)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            phi = Phi[idx_batch]
            yy = y[idx_batch]
            S = phi @ W + b
            g = softmax_grad(S, yy)
            grad_W = phi.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Split weights for efficient inference layout
    W_lin = W[:d]  # (d, C)
    W_quad_full = np.zeros((d, d, C), dtype=np.float32)
    idx = d
    for i in range(d):
        for j in range(i, d):
            W_quad_full[i, j] = W[idx]
            idx += 1

    # Pack: magic, d, C, feat_count | mean[d] | inv_std[d] | W_lin[d*C] | W_quad[d*d*C] | bias[C]
    out = struct.pack("<4i", MAGIC, d, C, feat_count)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += W_quad_full.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], feat_count = hd[3];
    if (d != 64 || C != 10 || feat_count != 2144) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16 + (long)d * 4 * 2 + (long)d * C * 4 + (long)d * d * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 4);
    float *mean = ptr; ptr += d;
    float *inv_std = ptr; ptr += d;
    float *W_lin = ptr; ptr += (long)d * C;
    float *W_quad = ptr; ptr += (long)d * d * C;
    float *bias = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[10];
    float z[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) * inv_std[j];

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        for (int j = 0; j < d; j++) {
            float zj = z[j];
            const float *w = W_lin + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += zj * w[c];
        }

        for (int i1 = 0; i1 < d; i1++) {
            float zi = z[i1];
            const float *w_row = W_quad + (long)i1 * d * C;
            for (int j = i1; j < d; j++) {
                float zij = zi * z[j];
                const float *w = w_row + (long)j * C;
                for (int c = 0; c < C; c++) scores[c] += zij * w[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```