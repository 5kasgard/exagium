```hypothesis
Family: label-rff (Random Fourier Features). It approximates an RBF kernel by mapping z-scored inputs through a random projection (cosine) then a linear layer. The number of features D is chosen on the tuning split (last 20% of train). This captures pixel interactions missed by linear models. Expected to beat label-linear (0.9613) on dev with D=32-64, at cost ~D/10 of label-mlp16. Failure if dev accuracy ≤ label-linear or cost > label-mlp16 for same accuracy.
```

```python
import json, math, struct, sys

import numpy as np

D_CANDIDATES = [16, 32, 64, 128]
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_linear(Z, y, C, rng):
    n, D = Z.shape
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n_all = X_all.shape[0]

    mu = X_all.mean(axis=0).astype(np.float64)
    sd = X_all.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    X_z = (X_all - mu) / sd

    n_tune = n_all // 5
    X_train = X_z[:-n_tune]
    y_train = y_all[:-n_tune]
    X_tune = X_z[-n_tune:]
    y_tune = y_all[-n_tune:]

    best_D = None
    best_acc = -1.0
    rng = np.random.default_rng(SEED)

    for D in D_CANDIDATES:
        proj_rng = np.random.default_rng(12345 + D)
        W_proj = proj_rng.normal(0, 1, (d, D)).astype(np.float32)
        b_proj = proj_rng.uniform(0, 2 * math.pi, D).astype(np.float32)

        Z_train = np.cos(X_train.astype(np.float32) @ W_proj + b_proj) * math.sqrt(2.0 / D)
        Z_tune = np.cos(X_tune.astype(np.float32) @ W_proj + b_proj) * math.sqrt(2.0 / D)

        W_cls, b_cls = train_linear(Z_train, y_train, C, np.random.default_rng(SEED))

        S = Z_tune @ W_cls + b_cls
        pred = S.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_D = D

    D = best_D
    proj_rng = np.random.default_rng(12345 + D)
    W_proj = proj_rng.normal(0, 1, (d, D)).astype(np.float32)
    b_proj = proj_rng.uniform(0, 2 * math.pi, D).astype(np.float32)
    Z_all = np.cos(X_z.astype(np.float32) @ W_proj + b_proj) * math.sqrt(2.0 / D)
    W_cls, b_cls = train_linear(Z_all, y_all, C, np.random.default_rng(SEED))

    T = np.zeros((d, 256, D), dtype=np.float32)
    for j in range(d):
        scale = (np.arange(256, dtype=np.float32) - mu[j]) / sd[j]
        T[j] = scale[:, None] * W_proj[j]

    magic = 0x52464631
    out = struct.pack("<4i", magic, d, D, C)
    out += T.astype("<f4").tobytes()
    out += b_proj.astype("<f4").tobytes()
    out += W_cls.astype("<f4").tobytes()
    out += b_cls.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* RFF family for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class. */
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
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256 || D < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * D + D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b_proj = T + (long)d * 256 * D;
    const float *W_cls = b_proj + D;
    const float *b_cls = W_cls + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * D);
    float *rff = malloc(sizeof(float) * D);
    float *sc = malloc(sizeof(float) * C);

    const float sqrt_2_over_D = sqrtf(2.0f / D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int u = 0; u < D; u++) acc[u] = b_proj[u];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * D;
            for (int u = 0; u < D; u++) acc[u] += t[u];
        }
        for (int u = 0; u < D; u++) rff[u] = cosf(acc[u]) * sqrt_2_over_D;

        for (int c = 0; c < C; c++) sc[c] = b_cls[c];
        for (int u = 0; u < D; u++) {
            float r = rff[u];
            const float *w = W_cls + (long)u * C;
            for (int c = 0; c < C; c++) sc[c] += r * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```