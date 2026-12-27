```hypothesis
Family: poly2-linear — a degree-2 polynomial-feature softmax classifier (all pixel products z_i*z_j, i<=j, on z-scored pixels) trained with Adam, exported as one weight table over quadratic features. Earlier poly attempts reached 0.9895 dev accuracy, the best known on this task, so quadratic pixel interactions capture digit-stroke conjunctions a linear model misses (label-linear only 0.9613) at far lower inference cost than gbdt's 41k Ir/item: ~2080 table lookups with one multiply each. Failure signature: if quadratic interactions don't help, dev accuracy will land near label-linear (<=0.97) rather than >=0.985, showing optdigits is already near-linearly separable and the extra features only add variance.
```
```python
"""Degree-2 polynomial softmax for label tasks with fixed-size ordinal byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Pixels are z-scored per byte column; features are [z_j for all d] then [z_i*z_j for i<=j].
Softmax + Adam, minibatch 128, L2. Weights format: int32 magic 0x32594C50, d, C, K; float32
mu[d], sd[d], W[K][C] (feature order: d linear terms, then pairs (i,j) i<=j row-major), b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 128, 150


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)
    ii, jj = np.triu_indices(d)  # P = d*(d+1)/2 pair indices, i<=j
    Q = Z[:, ii] * Z[:, jj]
    F = np.concatenate([Z, Q], axis=1)  # n x K, K = d + P
    n, K = F.shape
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            f, yy = F[idx], y[idx]
            S = f @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = f.T @ g + L2 * W
            gb = g.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x32594C50, d, C, K)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Degree-2 polynomial softmax: ./infer weights.bin in.rec N
 * Each input record is d bytes (pixel counts); output is one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x32594C50, d, C, K; float32 mu[d], sd[d], W[K][C] (feature order: d linear
 * terms, then pairs (i,j) with i<=j row-major), b[C]. */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x32594C50) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    long P = (long)d * (d + 1) / 2;
    if (d < 1 || C < 1 || C > 256 || K != d + P ||
        nw != 16 + 4L * (2L * d + (long)K * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + d;
    const float *W = sd + d;
    const float *b = W + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[256], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = ((float)xi[j] - mu[j]) / sd[j];
        for (int c = 0; c < C; c++) s[c] = b[c];
        const float *row = W;
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            for (int c = 0; c < C; c++) s[c] += row[c] * zj;
            row += C;
        }
        for (int a = 0; a < d; a++) {
            float za = z[a];
            for (int c = a; c < d; c++) {
                float zz = za * z[c];
                for (int c2 = 0; c2 < C; c2++) s[c2] += row[c2] * zz;
                row += C;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```