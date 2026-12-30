```hypothesis
Family: label-localpoly (Local Polynomial). Exploits 2D spatial structure of 8x8 digits via z-scored linear features plus pairwise products of 4-connected neighbors (112 pairs). Captures stroke geometry better than linear models while avoiding full polynomial cost. Trains a linear classifier via Adam on 176 features. Failure if dev accuracy ≤ 0.9791 (GBT level) or inference cost > 10k Ir/item.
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


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    pairs = []
    for r in range(8):
        for c in range(8):
            idx = r * 8 + c
            if r + 1 < 8:
                pairs.append((idx, (r + 1) * 8 + c))
            if c + 1 < 8:
                pairs.append((idx, r * 8 + (c + 1)))
    P = len(pairs)

    rng = np.random.default_rng(SEED)

    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0

    E = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        E[j] = (np.arange(256, dtype=np.float32) - mu[j]) / sd[j]

    Z_lin = E[np.arange(d)[:, None], X.T].T
    Z_quad = np.zeros((n, P), dtype=np.float32)
    for p, (j, k) in enumerate(pairs):
        Z_quad[:, p] = Z_lin[:, j] * Z_lin[:, k]

    Z = np.concatenate([Z_lin, Z_quad], axis=1).astype(np.float32)
    k = Z.shape[1]

    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            g = softmax_grad(scores, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x4C504C31
    out = struct.pack("<4i", magic, d, P, C)
    out += E.astype("<f4").tobytes()
    out += W[:d].astype("<f4").tobytes()
    out += W[d:].astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    pairs_arr = np.array(pairs, dtype=np.uint16)
    out += pairs_arr.astype("<H").tobytes()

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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4C504C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64 || P != 112) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16
        + (long)d * 256 * 4
        + (long)d * C * 4
        + (long)P * C * 4
        + (long)C * 4
        + (long)P * 2 * 2;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *ptr = wb + 16;
    float *E = (float *)ptr; ptr += (long)d * 256 * 4;
    float *W_lin = (float *)ptr; ptr += (long)d * C * 4;
    float *W_quad = (float *)ptr; ptr += (long)P * C * 4;
    float *b = (float *)ptr; ptr += (long)C * 4;
    uint16_t *pairs = (uint16_t *)ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            norm[j] = E[(long)j * 256 + xi[j]];
        }

        for (int c = 0; c < C; c++) scores[c] = b[c];

        for (int j = 0; j < d; j++) {
            float v = norm[j];
            const float *w = W_lin + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += v * w[c];
        }

        for (int p = 0; p < P; p++) {
            int j = pairs[2 * p];
            int k = pairs[2 * p + 1];
            float prod = norm[j] * norm[k];
            const float *w = W_quad + (long)p * C;
            for (int c = 0; c < C; c++) scores[c] += prod * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```