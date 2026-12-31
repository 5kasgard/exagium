```hypothesis
The factorized embedding model shares statistical strength across the 64 time steps via a global 256×W embedding matrix E and position-specific 64×W scaling matrix D, followed by a ReLU hidden layer (W=32) and a linear output. This reduces parameters (≈5k vs 32k for label-linear) while capturing non-linear interactions. It should excel because anomalies (spike, level shift, frequency change) are deviations from a shared sinusoidal pattern that the global embeddings can model. If dev accuracy does not exceed label-linear by ≥0.5%, the factorization may be too restrictive.
```

```python
"""Factorized embedding family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: shared embedding E[256,W], position scaling D[64,W], bias b1[W], ReLU, W2[W,C], b2[C].
Exported as: magic 0x46414331, d, W, C; float32 E[256*W], D[d*W], b1[W], W2[W*C], b2[C]."""
import json, math, struct, sys

import numpy as np

W = 32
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
    # E: 256 x W, D: d x W, b1: W, W2: W x C, b2: C
    scale_E = math.sqrt(6.0 / (256 + W))
    E = rng.uniform(-scale_E, scale_E, (256, W)).astype(np.float32)
    scale_D = math.sqrt(6.0 / (d + W))
    D = rng.uniform(-scale_D, scale_D, (d, W)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    scale_W2 = math.sqrt(6.0 / (W + C))
    W2 = rng.uniform(-scale_W2, scale_W2, (W, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [E, D, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = xb.shape[0]

            # Forward
            Z = np.zeros((bsz, W), np.float32)
            for j in range(d):
                v = xb[:, j]
                Z += E[v] * D[j]
            Z += b1
            H = np.maximum(Z, 0, dtype=np.float32)
            logits = H @ W2 + b2

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            dlogits = probs / bsz

            # Backward
            dW2 = H.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dH = dlogits @ W2.T
            dZ = dH * (Z > 0)
            db1 = dZ.sum(axis=0)

            dE = np.zeros_like(E)
            dD = np.zeros_like(D)
            for j in range(d):
                v = xb[:, j]
                np.add.at(dE, v, dZ * D[j])
                dD[j] = np.sum(dZ * E[v], axis=0)

            # L2 on E, D, W2
            dE += L2 * E
            dD += L2 * D

            grads = [dE, dD, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x46414331  # 'FAC1'
    out = struct.pack("<4i", magic, d, W, C)
    out += E.astype("<f4").tobytes()
    out += D.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorized embedding model for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class. */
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
    if (nw < 16 || hd[0] != 0x46414331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], W = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)256 * W + (long)d * W + W + (long)W * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *D = E + 256L * W;
    const float *b1 = D + (long)d * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)W * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *e = E + (long)xi[j] * W;
            const float *dj = D + (long)j * W;
            for (int w = 0; w < W; w++) acc[w] += e[w] * dj[w];
        }
        for (int w = 0; w < W; w++) if (acc[w] < 0.0f) acc[w] = 0.0f;

        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int w = 0; w < W; w++) {
            float a = acc[w];
            for (int c = 0; c < C; c++) scores[c] += a * W2[(long)w * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```