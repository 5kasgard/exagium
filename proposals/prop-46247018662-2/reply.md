```hypothesis
Family: label-mlp2h (two-hidden-layer MLP with 128 and 64 ReLU units). The 16-byte context is embedded per position (16×256→128), then two ReLU layers (128→64→65). This captures pairwise byte interactions missed by linear models, while the bottleneck keeps inference cost near label-linear (≈270k multiply-adds). If dev accuracy ≤0.34 or Ir/item >15000, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

H1 = 128
H2 = 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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

    rng = np.random.default_rng(SEED)
    # T1: (d, 256, H1)
    T1 = (rng.normal(0, math.sqrt(2.0 / (256 * d)), (d, 256, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [T1, b1, W2, b2, W3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]
            msize = len(yy)

            # Forward
            acc1 = np.broadcast_to(b1, (msize, H1)).copy()
            for j in range(d):
                acc1 += T1[j, x[:, j]]
            h1 = np.maximum(acc1, 0)
            acc2 = np.broadcast_to(b2, (msize, H2)).copy()
            acc2 += h1 @ W2
            h2 = np.maximum(acc2, 0)
            logits = np.broadcast_to(b3, (msize, C)).copy()
            logits += h2 @ W3

            # Loss gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(msize), yy] -= 1.0
            dlogits = probs / msize

            # Backward
            dW3 = h2.T @ dlogits
            db3 = dlogits.sum(axis=0)
            dh2 = dlogits @ W3.T
            dacc2 = dh2 * (acc2 > 0)
            dW2 = h1.T @ dacc2
            db2 = dacc2.sum(axis=0)
            dh1 = dacc2 @ W2.T
            dacc1 = dh1 * (acc1 > 0)
            db1 = dacc1.sum(axis=0)
            dT1 = np.zeros_like(T1)
            for j in range(d):
                np.add.at(dT1[j], x[:, j], dacc1)

            # L2 regularization
            dT1 += L2 * T1
            dW2 += L2 * W2
            dW3 += L2 * W3

            grads = [dT1, db1, dW2, db2, dW3, db3]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x4D4C5032  # "MLP2"
    header = struct.pack("<5i", magic, d, H1, H2, C)
    data = header
    data += T1.astype("<f4").tobytes()
    data += b1.astype("<f4").tobytes()
    data += W2.astype("<f4").tobytes()
    data += b2.astype("<f4").tobytes()
    data += W3.astype("<f4").tobytes()
    data += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(data)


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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected_floats = (long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T1 = (const float *)(hd + 5);
    const float *b1 = T1 + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc1 = malloc(sizeof(float) * H1);
    float *acc2 = malloc(sizeof(float) * H2);
    float *acc3 = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(acc1, b1, sizeof(float) * H1);
        for (int j = 0; j < d; j++) {
            const float *t = T1 + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) acc1[u] += t[u];
        }
        for (int u = 0; u < H1; u++) if (acc1[u] < 0.0f) acc1[u] = 0.0f;

        memcpy(acc2, b2, sizeof(float) * H2);
        for (int u = 0; u < H1; u++) {
            float h = acc1[u];
            if (h > 0.0f) {
                const float *w = W2 + (long)u * H2;
                for (int v = 0; v < H2; v++) acc2[v] += h * w[v];
            }
        }
        for (int v = 0; v < H2; v++) if (acc2[v] < 0.0f) acc2[v] = 0.0f;

        memcpy(acc3, b3, sizeof(float) * C);
        for (int v = 0; v < H2; v++) {
            float h = acc2[v];
            if (h > 0.0f) {
                const float *w = W3 + (long)v * C;
                for (int c = 0; c < C; c++) acc3[c] += h * w[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc3[c] > acc3[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```