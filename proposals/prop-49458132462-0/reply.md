```hypothesis
Family: label-poly2 (quadratic classifier on z-scored pixels).
Why: The linear model (label-linear) ignores pixel interactions; a quadratic model captures pairwise stroke patterns with only ~2144 features (64 linear + 2080 quadratic). Training is still a single linear layer with Adam, so it stays fast and deterministic. The C inference computes z-scores then all pairwise products followed by a matrix multiply — about 4× the FLOPs of label-linear but still well under 10k instructions/item.
Failure signal: If dev accuracy does not exceed 0.9613 (label-linear) or if CPU cost exceeds 20k Ir/item, the quadratic terms are not useful for this task.
```
```python
"""label-poly2: quadratic classifier on z-scored ordinal bytes.
python3 -s -P train.py card.json train.in train.key weights.bin
Expands each ordinal feature to z-score, then adds all pairwise products (i<=j).
Trains linear model on expanded features (D = d + d*(d+1)/2) with Adam.
Exports: magic 0x504F4C59, d, C, D; float32 mean[d], sd[d], W[D][C], b[C]."""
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
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # z-score each ordinal feature
    mean = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mean) / sd).astype(np.float32)  # (n, d)

    # quadratic expansion: linear terms + pairwise products (i<=j)
    n = Z.shape[0]
    D = d + d * (d + 1) // 2
    Z2 = np.empty((n, D), dtype=np.float32)
    Z2[:, :d] = Z
    col = d
    for i in range(d):
        for j in range(i, d):
            Z2[:, col] = Z[:, i] * Z[:, j]
            col += 1

    # linear model on expanded features
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z2[idx], y[idx]
            g = sg(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    magic = 0x504F4C59  # 'POLY'
    out = struct.pack("<4i", magic, d, C, D)
    out += mean.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (ordinal). Output: one byte class index.
 * Weights format: magic 0x504F4C59, int32 d, C, D; float32 mean[d], sd[d], W[D][C], b[C]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x504F4C59) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], D = hd[3];
    if (d < 1 || d > 256 || C < 1 || C > 256 || D != d + d*(d+1)/2) {
        fprintf(stderr, "bad header dims\n"); return 3;
    }
    long expected = 16L + 4L*(2*d + (long)D*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *sd = mean + d;
    const float *W = sd + d;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *z2 = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / sd[j];

        // quadratic expansion
        int col = 0;
        for (int j = 0; j < d; j++) z2[col++] = z[j];
        for (int i1 = 0; i1 < d; i1++) {
            for (int j = i1; j < d; j++) {
                z2[col++] = z[i1] * z[j];
            }
        }

        // scores = b + z2 @ W
        memcpy(scores, b, C * sizeof(float));
        for (int k = 0; k < D; k++) {
            float zk = z2[k];
            const float *wk = W + (long)k * C;
            for (int c = 0; c < C; c++) scores[c] += zk * wk[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```