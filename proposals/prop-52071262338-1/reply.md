```hypothesis
Family: label-elm — an extreme learning machine. A fixed random first layer (He-initialized ReLU weights on the z-scored bytes, seed 1, never trained) followed by a closed-form ridge regression to the one-hot labels.
Why here: the anomalies are simple pointwise/shift/frequency perturbations of a smooth sinusoid; ReLU features of standardized samples form a cheap nonlinear basis that linear/logistic (label-linear) cannot form, while closed-form ridge avoids the instability of SGD on 9.5% positives and trains in seconds, deterministically. The model exports exactly in the example table format (d, H, C; per-byte tables, b1, W2, b2), reusing the proven infer.c byte-for-byte, so the format-mismatch failure mode (79 crashes) is designed out.
Cost: H=128 hidden units -> ~64 table lookups per item plus a 128x2 dot, a few thousand instructions per item, comparable to linear at H=0 but with much higher capacity.
Falsified if: dev accuracy of the ELM does not exceed label-linear's (0.9595) or match 0.9750-class models; then the random basis adds nothing over raw z-scored bytes for these anomaly types.
```

```python
"""label-elm: extreme learning machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
First layer is fixed random ReLU weights on z-scored ordinal bytes (He init, seed 1, never trained);
the second layer (and intercept) is a closed-form ridge solve on one-hot targets.
Weights format (identical to the example table family):
int32 magic 0x54424C31, d, H, C; float32 T[d][256][W], b1[W]; float32 W2[H][C], b2[C]  (W = H).
"""
import json, math, struct, sys

import numpy as np

H_DIM = 128
SEED, LAM = 1, 0.1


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

    # z-score each ordinal byte position; per-byte tables reproduce this exactly
    mu = X.astype(np.float64).mean(axis=0)
    sd = X.astype(np.float64).std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = (X.astype(np.float64) - mu) / sd

    rng = np.random.default_rng(SEED)
    W1 = rng.standard_normal((d, H_DIM)) * math.sqrt(2.0 / d)  # He init, fixed
    Phi = np.maximum(Z @ W1, 0.0)                               # (n, H)
    Phi1 = np.concatenate([Phi, np.ones((n, 1))], axis=1)       # intercept column

    Y = np.zeros((n, C), dtype=np.float64)
    Y[np.arange(n), y] = 1.0

    A = Phi1.T @ Phi1 + LAM * np.eye(H_DIM + 1)
    sol = np.linalg.solve(A, Phi1.T @ Y)                        # (H+1, C), float64
    W2 = sol[:-1, :].astype(np.float32)
    b2 = sol[-1, :].astype(np.float32)

    # fold standardization and W1 into per-byte lookup tables: T[j][b][h] = W1[j,h]*(b-mu_j)/sd_j
    b = np.arange(256, dtype=np.float64)[:, None]               # (256, 1)
    T = ((b - mu[None, :]) / sd[None, :])[None, :, :] * W1.T[:, None, :]  # (d,256,H)
    T = T.astype(np.float32)
    b1 = np.zeros(H_DIM, np.float32)

    out = struct.pack("<4i", 0x54424C31, d, H_DIM, C)
    out += np.ascontiguousarray(T).astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += np.ascontiguousarray(W2).astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-elm: random-ReLU first layer + ridge second layer, exported as per-byte tables.
 * ./infer weights.bin in.rec N — same format as the table family: see train.py. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```