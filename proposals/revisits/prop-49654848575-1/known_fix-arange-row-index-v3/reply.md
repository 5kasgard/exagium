```hypothesis
Family: label-emb-mlp (positional embeddings + 2-layer ReLU MLP). Tinyshakespeare character prediction benefits from modeling interactions between context positions; a 2-layer MLP on positional embeddings (128, 64) can capture higher-order n-gram patterns while generalizing better than Kneser-Ney backoff. If dev accuracy <= 0.5157 or inference cost > 2x label-linear, the approach fails.
```

```python
"""label-emb-mlp: positional embeddings + two ReLU layers for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: 16 positions x 256 byte values -> embedding dim 128 (fused as T1),
ReLU -> hidden 64 (W2,b2) -> ReLU -> output 65 (W3,b3).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x4D4C5031, d, H1, H2, C; float32 T1[d*256*H1], b1[H1], W2[H1*H2], b2[H2], W3[H2*C], b3[C]."""
import json, math, struct, sys

import numpy as np

H1, H2 = 128, 64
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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    T1 = (rng.normal(0, math.sqrt(2.0 / 256), (d, 256, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [T1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = xb.shape[0]

            # Forward
            acc1 = b1 + np.sum(T1[np.arange(d), xb.T, :], axis=0)  # (bs, H1)
            h1 = np.maximum(acc1, 0)
            acc2 = h1 @ W2 + b2
            h2 = np.maximum(acc2, 0)
            acc3 = h2 @ W3 + b3

            # Softmax cross-entropy gradient
            maxv = acc3.max(axis=1, keepdims=True)
            expv = np.exp(acc3 - maxv)
            probs = expv / expv.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            d_acc3 = probs / bs  # (bs, C)

            # Backward
            d_W3 = h2.T @ d_acc3
            d_b3 = d_acc3.sum(axis=0)
            d_h2 = d_acc3 @ W3.T
            d_acc2 = d_h2 * (acc2 > 0)
            d_W2 = h1.T @ d_acc2
            d_b2 = d_acc2.sum(axis=0)
            d_h1 = d_acc2 @ W2.T
            d_acc1 = d_h1 * (acc1 > 0)
            d_b1 = d_acc1.sum(axis=0)

            # d_T1: accumulate per position
            d_T1 = np.zeros_like(T1)
            for j in range(d):
                # xb[:, j] gives byte values for position j, shape (bs,)
                # d_acc1 shape (bs, H1)
                np.add.at(d_T1[j], xb[:, j], d_acc1)

            grads = [d_T1, d_b1, d_W2, d_b2, d_W3, d_b3]

            # L2 regularization
            for p, g in zip(params, grads):
                if p.ndim > 1 or p is b1 or p is b2 or p is b3:  # all params get L2
                    g += L2 * p

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x4D4C5031  # "MLP1"
    header = struct.pack("<4i", magic, d, H1, H2, C)
    # Flatten in order: T1, b1, W2, b2, W3, b3
    out = header
    out += T1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x4D4C5031, d, H1, H2, C; float32 T1[d*256*H1], b1[H1], W2[H1*H2], b2[H2], W3[H2*C], b3[C]. */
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
    if (nw < 20 || hd[0] != 0x4D4C5031) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (d != 16 || C != 65 || H1 <= 0 || H2 <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected_floats = (size_t)d * 256 * H1 + H1 + (size_t)H1 * H2 + H2 + (size_t)H2 * C + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T1 = (const float *)(hd + 5);
    const float *b1 = T1 + (size_t)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (size_t)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (size_t)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc1 = malloc(sizeof(float) * H1);
    float *acc2 = malloc(sizeof(float) * H2);
    float *acc3 = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // acc1 = b1
        memcpy(acc1, b1, H1 * sizeof(float));
        // accumulate T1 contributions
        for (int j = 0; j < d; j++) {
            const float *t = T1 + ((size_t)j * 256 + xi[j]) * H1;
            for (int h = 0; h < H1; h++) acc1[h] += t[h];
        }
        // ReLU
        for (int h = 0; h < H1; h++) if (acc1[h] < 0.0f) acc1[h] = 0.0f;

        // acc2 = b2 + acc1 @ W2
        for (int h = 0; h < H2; h++) acc2[h] = b2[h];
        for (int h1 = 0; h1 < H1; h1++) {
            float a = acc1[h1];
            if (a == 0.0f) continue;
            const float *w = W2 + (size_t)h1 * H2;
            for (int h2 = 0; h2 < H2; h2++) acc2[h2] += a * w[h2];
        }
        // ReLU
        for (int h = 0; h < H2; h++) if (acc2[h] < 0.0f) acc2[h] = 0.0f;

        // acc3 = b3 + acc2 @ W3
        for (int c = 0; c < C; c++) acc3[c] = b3[c];
        for (int h2 = 0; h2 < H2; h2++) {
            float a = acc2[h2];
            if (a == 0.0f) continue;
            const float *w = W3 + (size_t)h2 * C;
            for (int c = 0; c < C; c++) acc3[c] += a * w[c];
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc3[c] > acc3[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(acc1); free(acc2); free(acc3);
    return 0;
}
```