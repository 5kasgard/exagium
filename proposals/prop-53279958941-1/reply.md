```hypothesis
Family: label-locpoly (local degree-2 polynomial features + multinomial logistic regression). Digits are 8x8 images where strokes create strong pixel correlations within 3x3 neighborhoods; restricting quadratic terms to Chebyshev distance ≤1 captures this with only ~300 extra features (vs 2080 full quadratic). Inference costs ~3650 multiply-adds (~29k Ir/item, below label-gbdt's 41k) while modeling local shape. If dev accuracy < 0.979, local interactions are insufficient or optimization failed.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
RADIUS = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def get_pairs(d, radius):
    pairs = []
    for i in range(d):
        r1, c1 = divmod(i, 8)
        for j in range(i, d):
            r2, c2 = divmod(j, 8)
            if max(abs(r1 - r2), abs(c1 - c2)) <= radius:
                pairs.append((i, j))
    return pairs

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_bytes.shape[0]
    assert d == 64

    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    Z = (X - mean) / std

    pairs = get_pairs(d, RADIUS)
    n_pairs = len(pairs)
    D = 1 + d + n_pairs

    Phi = np.empty((n, D), dtype=np.float32)
    Phi[:, 0] = 1.0
    Phi[:, 1:1+d] = Z
    for idx, (i, j) in enumerate(pairs):
        Phi[:, 1+d+idx] = Z[:, i] * Z[:, j]

    Y = np.zeros((n, C), dtype=np.float32)
    Y[np.arange(n), y] = 1.0

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)

    mW, vW = np.zeros_like(W), np.zeros_like(W)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Phi_b = Phi[idx]
            Y_b = Y[idx]
            S = Phi_b @ W
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            G = (P - Y_b) / len(idx)
            grad_W = Phi_b.T @ G + L2 * W
            t += 1
            mW = 0.9 * mW + 0.1 * grad_W
            vW = 0.999 * vW + 0.001 * grad_W * grad_W
            mW_hat = mW / (1 - 0.9**t)
            vW_hat = vW / (1 - 0.999**t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)

    inv_std = 1.0 / std
    magic = 0x4C4F4332
    out = struct.pack("<5i", magic, d, C, RADIUS, n_pairs)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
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

static void gen_pairs(int d, int radius, int *pair_i, int *pair_j, int *n_pairs) {
    int cnt = 0;
    for (int i = 0; i < d; i++) {
        int r1 = i / 8, c1 = i % 8;
        for (int j = i; j < d; j++) {
            int r2 = j / 8, c2 = j % 8;
            int dr = r1 > r2 ? r1 - r2 : r2 - r1;
            int dc = c1 > c2 ? c1 - c2 : c2 - c1;
            if (dr <= radius && dc <= radius) {
                pair_i[cnt] = i;
                pair_j[cnt] = j;
                cnt++;
            }
        }
    }
    *n_pairs = cnt;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x4C4F4332) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], radius = hd[3], n_pairs = hd[4];
    if (d != 64 || C != 10 || radius != 1) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int D = 1 + d + n_pairs;
    long expected = 20L + 4L * (d + d + (long)D * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float *)(hd + 5);
    float *inv_std = mean + d;
    float *W = inv_std + d;

    int *pair_i = malloc(n_pairs * sizeof(int));
    int *pair_j = malloc(n_pairs * sizeof(int));
    int np_check;
    gen_pairs(d, radius, pair_i, pair_j, &np_check);
    if (np_check != n_pairs) { fprintf(stderr, "pair mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    float *z = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) * inv_std[j];

        for (int c = 0; c < C; c++) score[c] = W[c];

        for (int j = 0; j < d; j++) {
            float zj = z[j];
            int w_idx = (1 + j) * C;
            for (int c = 0; c < C; c++) score[c] += zj * W[w_idx + c];
        }

        for (int p = 0; p < n_pairs; p++) {
            float prod = z[pair_i[p]] * z[pair_j[p]];
            int w_idx = (1 + d + p) * C;
            for (int c = 0; c < C; c++) score[c] += prod * W[w_idx + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```