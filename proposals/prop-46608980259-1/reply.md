```hypothesis
Family: label-pairwise. Adds 112 local pairwise products (4-connected 8x8 grid) to 64 z-scored pixels,
then logistic regression. Captures stroke continuity in digits; 176 features stay tiny.
Beats label-linear (96.1%) if local correlations matter. Fails if dev accuracy ≤ 0.9613 or
Ir/item > 2× label-linear (~10k).
```
```python
"""label-pairwise: logistic regression on 64 z-scored pixels + 112 local pairwise products (4-connected 8x8 grid).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Exports dense weights: magic, d, P, C; mu[d], sigma[d], pairs[P*2], W[(d+P)*C], b[C]."""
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
    assert d == 64

    # 4-connected pairs on 8x8 grid: right and down neighbors
    pairs = []
    for r in range(8):
        for c in range(8):
            idx = r * 8 + c
            if c < 7:
                pairs.append((idx, idx + 1))
            if r < 7:
                pairs.append((idx, idx + 8))
    P = len(pairs)
    pairs = np.array(pairs, dtype=np.int32)

    rng = np.random.default_rng(SEED)

    # Z-score per pixel
    mu = X.mean(axis=0).astype(np.float32)
    sigma = X.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    Z = ((X - mu) / sigma).astype(np.float32)

    # Pairwise products
    Z_pair = Z[:, pairs[:, 0]] * Z[:, pairs[:, 1]]

    # Combined features
    X_feat = np.concatenate([Z, Z_pair], axis=1).astype(np.float32)
    n, k = X_feat.shape

    # Logistic regression with Adam
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_feat[idx], y[idx]
            logits = xb @ W + b
            g = softmax_grad(logits, yb)
            grad_W = xb.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Save weights
    magic = 0x50414952  # 'PAIR'
    out = struct.pack("<4i", magic, d, P, C)
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    out += pairs.astype("<i").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-pairwise: ./infer weights.bin in.rec N
 * Input: d=64 bytes. Features: z-scored pixels + 112 local pairwise products.
 * Weights: magic 0x50414952, d, P, C; float32 mu[d], sigma[d]; int32 pairs[P][2]; float32 W[(d+P)*C], b[C].
 * Output: one byte class per record (4-byte LE length + byte). */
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
    int32_t *hdi = (int32_t *)wb;
    if (nw < 16 || hdi[0] != 0x50414952) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdi[1], P = hdi[2], C = hdi[3];
    if (d != 64 || P != 112 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    int K = d + P;

    long expected = 16 + 4L*d + 4L*d + 8L*P + 4L*K*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mu = (float *)(wb + 16);
    float *sigma = mu + d;
    int32_t *pairs = (int32_t *)((unsigned char *)sigma + 4*d);
    float *W = (float *)((unsigned char *)pairs + 8*P);
    float *b = W + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *feat = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sigma[j];

        memcpy(feat, z, d * sizeof(float));
        for (int p = 0; p < P; p++) {
            int i1 = pairs[2*p];
            int i2 = pairs[2*p + 1];
            feat[d + p] = z[i1] * z[i2];
        }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < K; f++) {
            float fv = feat[f];
            if (fv == 0.0f) continue;
            const float *wcol = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += fv * wcol[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```