```hypothesis
Family: label-dct2 — linear classifier on 2D DCT coefficients of the 8×8 image plus their element-wise squares (128 features). The DCT concentrates stroke energy into low-frequency coefficients; squaring adds non-linear energy features. A linear model on this basis should exceed label-linear (0.9613) and approach GBDT (0.9791) at far lower cost (~10k Ir/item). If dev accuracy < 0.970, the DCT basis adds insufficient discriminative power over pixel-space quadratics.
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


def dct2_matrix():
    """Orthonormal 2D DCT-II matrix for 8x8, shape (64, 64) as float32."""
    n = 8
    alpha = np.ones(n, np.float64) * np.sqrt(2.0 / n)
    alpha[0] = np.sqrt(1.0 / n)
    u = np.arange(n).reshape(-1, 1)
    x = np.arange(n).reshape(1, -1)
    C1 = alpha[:, None] * np.cos((2 * x + 1) * u * np.pi / (2 * n))
    C2 = np.kron(C1, C1)  # (64, 64)
    return C2.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    DCT = dct2_matrix()  # (64, 64)
    Xf = X.astype(np.float32)
    Y = Xf @ DCT.T  # (n, 64)

    mu = Y.mean(axis=0)
    sd = Y.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Y - mu) / sd  # (n, 64)
    Feat = np.concatenate([Z, Z * Z], axis=1).astype(np.float32)  # (n, 128)

    n, k = Feat.shape
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            z, yy = Feat[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x44435432  # 'DCT2'
    hdr = struct.pack("<4i", magic, d, 128, C)
    body = DCT.tobytes() + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)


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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x44435432) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 64 || D != 128 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + (long)d * d * 4 + (long)d * 4 * 2 + (long)D * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *DCT = (const float *)(hd + 4);
    const float *mu = DCT + (long)d * d;
    const float *sd = mu + d;
    const float *W = sd + d;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *y = malloc(sizeof(float) * d);
    float *z = malloc(sizeof(float) * d);
    float *feat = malloc(sizeof(float) * D);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) y[j] = xi[j];
        for (int u = 0; u < d; u++) {
            float acc = 0.0f;
            const float *row = DCT + (long)u * d;
            for (int j = 0; j < d; j++) acc += row[j] * y[j];
            z[u] = (acc - mu[u]) / sd[u];
        }
        for (int u = 0; u < d; u++) {
            feat[u] = z[u];
            feat[u + d] = z[u] * z[u];
        }
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int f = 0; f < D; f++) {
            float xf = feat[f];
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) logits[c] += xf * wf[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```