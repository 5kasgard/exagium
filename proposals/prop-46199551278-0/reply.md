```hypothesis
Factorization Machine (FM) with embedding dimension K=8. FMs model pairwise feature interactions explicitly, which is crucial for tabular data like Adult (e.g., education × occupation). The model has ~32k parameters (similar to label-mlp16) and inference cost ~260 multiply-adds/item (comparable to label-mlp16's 256). We expect accuracy >0.855 (beating label-linear's 0.8524) and competitive with label-mlp16 (0.8591). If dev accuracy ≤0.852, the interaction modeling does not help enough.
```

```python
"""Factorization Machine for tabular label tasks: binary FM with per-feature embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, Adam, L2. Weights: magic, d, K, W_lin[d*256], V[d*256*K], b."""
import json, math, struct, sys

import numpy as np

K = 8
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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)  # 0/1
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Parameters
    W_lin = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    b = np.float32(0.0)

    params = [W_lin, V, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            lin = b + np.sum(W_lin[np.arange(d), xb.T], axis=0)  # (B,)
            S = np.zeros((B, K), dtype=np.float32)
            S2 = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                v = V[j, xb[:, j], :]   # (B, K)
                S += v
                S2 += v * v
            inter = 0.5 * np.sum(S * S - S2, axis=1)
            logit = lin + inter

            # Binary cross-entropy gradient: dL/dlogit = sigmoid(logit) - y
            p = 1.0 / (1.0 + np.exp(-logit))
            g = p - yb   # (B,)

            # Gradients
            db = np.sum(g).astype(np.float32)

            grad_W = np.zeros_like(W_lin)
            for j in range(d):
                np.add.at(grad_W[j], xb[:, j], g)

            grad_V = np.zeros_like(V)
            for j in range(d):
                v_j = V[j, xb[:, j], :]      # (B, K)
                S_j = S - v_j                # (B, K)
                for f in range(K):
                    np.add.at(grad_V[j, :, f], xb[:, j], g * S_j[:, f])

            # L2 regularization
            grad_W += L2 * W_lin
            grad_V += L2 * V

            grads = [grad_W, grad_V, db]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Save weights: magic, d, K, W_lin, V, b
    magic = 0x464D3130  # 'FM10'
    out = struct.pack("<3i", magic, d, K)
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += np.array([b], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class 0/1). */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x464D3130) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], K = (int)hd[2];
    if (d <= 0 || d > 256 || K <= 0 || K > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (d * 256 + d * 256 * K + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W_lin = (const float *)(hd + 3);
    const float *V = W_lin + (long)d * 256;
    const float *b = V + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = b[0];
        float S[256];  // K <= 256, but we know K=8
        float S2[256];
        for (int f = 0; f < K; f++) { S[f] = 0.0f; S2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            lin += W_lin[(long)j * 256 + v];
            const float *vj = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = vj[f];
                S[f] += val;
                S2[f] += val * val;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += 0.5f * (S[f] * S[f] - S2[f]);
        float logit = lin + inter;

        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```