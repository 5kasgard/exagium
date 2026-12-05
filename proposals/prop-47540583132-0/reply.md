```hypothesis
Family: label-linearpair. Augment the 64 raw pixels with 112 pairwise products of horizontally and vertically adjacent pixels (8x7 + 7x8), then train a logistic regression (linear model) on the 176 features. This captures local stroke correlations at minimal inference cost (dot product of 176 floats). If dev accuracy does not exceed label-linear's 0.9613, the pairwise products add no useful signal for this dataset.
```

```python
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


def augment(X):  # X: (n, 64) uint8
    n = X.shape[0]
    img = X.reshape(n, 8, 8).astype(np.uint16)  # avoid overflow in product
    # horizontal products: (i,j)*(i,j+1) -> 8*7 = 56
    hor = img[:, :, :-1] * img[:, :, 1:]
    # vertical products: (i,j)*(i+1,j) -> 7*8 = 56
    ver = img[:, :-1, :] * img[:, 1:, :]
    aug = np.concatenate([hor.reshape(n, -1), ver.reshape(n, -1)], axis=1)  # (n, 112)
    return np.concatenate([X, aug], axis=1).astype(np.float32)  # (n, 176)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    X_aug = augment(X)
    n, d = X_aug.shape

    rng = np.random.default_rng(SEED)
    # z-score each feature
    mu = X_aug.mean(axis=0)
    sd = X_aug.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((X_aug - mu) / sd).astype(np.float32)

    # linear model
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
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

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # save weights
    magic = 0x4C505031  # 'LPP1'
    out = struct.pack("<3i", magic, d, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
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
    if (nw < 12 || hd[0] != 0x4C505031) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d != 176) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L * d * 2 + 4L * d * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + d;
    const float *W = sd + d;
    const float *b = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);
    uint16_t img[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) img[j] = xi[j];

        // raw pixels
        for (int j = 0; j < 64; j++) feat[j] = (img[j] - mu[j]) / sd[j];
        // horizontal products
        int idx = 64;
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 7; c++) {
                int p = r * 8 + c;
                float val = (float)img[p] * img[p + 1];
                feat[idx] = (val - mu[idx]) / sd[idx];
                idx++;
            }
        }
        // vertical products
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 8; c++) {
                int p = r * 8 + c;
                float val = (float)img[p] * img[p + 8];
                feat[idx] = (val - mu[idx]) / sd[idx];
                idx++;
            }
        }

        // linear scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            float f = feat[j];
            const float *w = W + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += f * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```