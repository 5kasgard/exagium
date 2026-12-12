```hypothesis
Family: label-gam (Generalized Additive Model with unary z-scored pixels + 2x2 pool categorical terms).
Why: Optdigits 8x8 strokes have local density patterns; 16 non-overlapping 2x2 pool sums (0-64) capture this nonlinearly via 65-category one-hot per pool, adding only 1040 features to 64 unary. Expects 97-98% dev accuracy (vs linear 96.1%) at ~1.3x linear cost (~6500 Ir/item).
Failure signal: dev accuracy <= 96.5% or Ir/item > 10000 indicates pools add insufficient signal or excessive overhead.
```
```python
"""label-gam: Generalized Additive Model with unary (z-scored) and 2x2 pool (categorical) terms.
python3 -s -P train.py card.json train.in train.key weights.bin
Exports: magic 0x47414D31, d, P, C; float32 T_unary[d][256][C], T_pool[P][65][C], bias[C]."""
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


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # 16 non-overlapping 2x2 pools on 8x8
    pools = []
    for by in range(0, 8, 2):
        for bx in range(0, 8, 2):
            idx = [by * 8 + bx, by * 8 + bx + 1, (by + 1) * 8 + bx, (by + 1) * 8 + bx + 1]
            pools.append(idx)
    P = len(pools)

    rng = np.random.default_rng(SEED)

    # Unary encodings: z-scored per pixel
    unary_enc = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        unary_enc.append(((np.arange(256) - mu) / sd).astype(np.float32))

    # Pool encodings: one-hot over sum 0..64
    pool_enc = np.eye(65, dtype=np.float32)

    # Compute pool sums
    pool_sums = np.zeros((n, P), dtype=np.int32)
    for p, idx in enumerate(pools):
        pool_sums[:, p] = X[:, idx].sum(axis=1)

    # Feature matrix: unary (d) + pool (P*65)
    Z_unary = np.column_stack([unary_enc[j][X[:, j]] for j in range(d)])
    Z_pool = np.zeros((n, P * 65), dtype=np.float32)
    for p in range(P):
        Z_pool[:, p * 65:(p + 1) * 65] = pool_enc[pool_sums[:, p]]
    Z = np.concatenate([Z_unary, Z_pool], axis=1).astype(np.float32)

    k = Z.shape[1]
    W1 = np.zeros((k, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            S -= S.max(axis=1, keepdims=True)
            P_exp = np.exp(S)
            P_exp /= P_exp.sum(axis=1, keepdims=True)
            P_exp[np.arange(len(yy)), yy] -= 1.0
            g = (P_exp / len(yy)).astype(np.float32)

            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export lookup tables
    T_unary = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        T_unary[j] = unary_enc[j][:, None] @ W1[j:j + 1, :]
    T_pool = np.zeros((P, 65, C), dtype=np.float32)
    for p in range(P):
        T_pool[p] = W1[d + p * 65:d + (p + 1) * 65, :]

    out = struct.pack("<4i", 0x47414D31, d, P, C)
    out += T_unary.astype("<f4").tobytes()
    out += T_pool.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-gam: GAM with unary and 2x2 pool terms. ./infer weights.bin in.rec N */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x47414D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d != 64 || P != 16 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }

    float *weights = (float *)(hd + 4);
    float *T_unary = weights;
    float *T_pool = T_unary + (long)d * 256 * C;
    float *bias = T_pool + (long)P * 65 * C;

    long expected = 16 + 4L * ((long)d * 256 * C + (long)P * 65 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);

    int pool_idx[16][4];
    int pi = 0;
    for (int by = 0; by < 8; by += 2) {
        for (int bx = 0; bx < 8; bx += 2) {
            pool_idx[pi][0] = by * 8 + bx;
            pool_idx[pi][1] = by * 8 + bx + 1;
            pool_idx[pi][2] = (by + 1) * 8 + bx;
            pool_idx[pi][3] = (by + 1) * 8 + bx + 1;
            pi++;
        }
    }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) acc[c] = bias[c];

        for (int j = 0; j < d; j++) {
            const float *t = T_unary + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }

        for (int p = 0; p < P; p++) {
            int sum = xi[pool_idx[p][0]] + xi[pool_idx[p][1]] + xi[pool_idx[p][2]] + xi[pool_idx[p][3]];
            const float *t = T_pool + ((long)p * 65 + sum) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```