```hypothesis
Family: label-tinymlp (tiny MLP with compact per-feature embeddings).
Why: optdigits has 64 ordinal features with small range 0–16. Standard MLP (label-mlp16) uses 256-entry tables per feature, wasting memory and cache. This family learns embeddings only for observed values (17 per feature), reducing weight size 15× (1 MB → 68 KB) while keeping identical model capacity. Expected: ≥97.5% dev accuracy (beating label-linear's 96.1%) at ≤5000 Ir/item (beating label-linear's 5058).
Failure: If dev accuracy <96.5% or Ir/item >6000, the compact representation or optimization is insufficient.
```

```python
"""label-tinymlp: tiny MLP with compact per-feature embedding tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Learns per-feature-value embeddings (size = observed range), sums them,
applies ReLU hidden layer (H=16), then linear to 10 classes. Adam optimizer.
Exports compact weights: magic 0x54494E59, d, H, C; per-feature min/max (uint8);
concatenated embedding tables (float32), b1, W2, b2."""
import json, math, struct, sys

import numpy as np

H = 16
C = 10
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
    n, d = X.shape
    assert C == card["classes"]

    rng = np.random.default_rng(SEED)

    # Determine value range per feature (all ordinal in this task)
    mins = X.min(axis=0).astype(np.uint8)
    maxs = X.max(axis=0).astype(np.uint8)
    sizes = (maxs - mins + 1).astype(np.int32)
    offsets = np.zeros(d + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(sizes)
    total_V = int(offsets[-1])
    W = H

    # Initialize parameters
    # Embeddings: per feature, per value, H-dim vector. Xavier for fan_in=1, fan_out=H
    scale = math.sqrt(6.0 / (1 + H))
    T = rng.uniform(-scale, scale, (total_V, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.uniform(-math.sqrt(6.0 / H), math.sqrt(6.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [T, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward: accumulate embeddings
            acc = np.tile(b1, (B, 1))  # (B, H)
            for j in range(d):
                off = offsets[j]
                sz = sizes[j]
                if sz == 1:
                    # All same value, add same vector
                    acc += T[off:off+1]
                else:
                    vals = xb[:, j] - mins[j]
                    # Gather rows
                    acc += T[off:off+sz][vals]

            # Hidden + output
            h = np.maximum(acc, 0, dtype=np.float32)
            logits = h @ W2 + b2

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            d_logits = probs / B  # (B, C)

            # Backprop
            d_W2 = h.T @ d_logits + L2 * W2
            d_b2 = d_logits.sum(axis=0)
            d_h = d_logits @ W2.T
            d_acc = d_h * (acc > 0)

            # Gradient for embeddings
            d_T = np.zeros_like(T)
            for j in range(d):
                off = offsets[j]
                sz = sizes[j]
                if sz == 1:
                    d_T[off:off+1] += d_acc.sum(axis=0, keepdims=True)
                else:
                    vals = xb[:, j] - mins[j]
                    np.add.at(d_T, off + vals, d_acc)

            d_b1 = d_acc.sum(axis=0)

            grads = [d_T, d_b1, d_W2, d_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Header: magic, d, H, C (4 int32)
    # Per feature: min, max (2 uint8 each)
    # Then T (total_V * H float32), b1 (H float32), W2 (H*C float32), b2 (C float32)
    magic = 0x54494E59  # "TINY"
    header = struct.pack("<4i", magic, d, H, C)
    minmax = b"".join(struct.pack("<BB", int(mins[j]), int(maxs[j])) for j in range(d))
    body = T.astype("<f4").tobytes() + b1.astype("<f4").tobytes() + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + minmax + body)


if __name__ == "__main__":
    main()
```

```c
/* label-tinymlp inference: ./infer weights.bin in.rec N
 * Compact per-feature embeddings + 1 ReLU layer. C11, libc+libm only. */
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
    if (hd[0] != 0x54494E59) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    int W = H;

    /* per-feature min/max */
    unsigned char *mm = wb + 16;
    if (nw < 16 + 2 * d) { fprintf(stderr, "truncated weights\n"); return 3; }
    uint8_t *mins = mm;
    uint8_t *maxs = mm + d;

    /* offsets into embedding table */
    int *sizes = malloc(d * sizeof(int));
    int *offsets = malloc((d + 1) * sizeof(int));
    offsets[0] = 0;
    for (int j = 0; j < d; j++) {
        sizes[j] = maxs[j] - mins[j] + 1;
        offsets[j + 1] = offsets[j] + sizes[j];
    }
    int total_V = offsets[d];

    /* pointer to float data after min/max */
    float *fdata = (float *)(mm + 2 * d);
    long expected_floats = (long)total_V * W + W + (long)H * C + C;
    long expected_bytes = 16 + 2 * d + 4 * expected_floats;
    if (nw != expected_bytes) {
        fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected_bytes);
        return 3;
    }
    float *T = fdata;
    float *b1 = T + (long)total_V * W;
    float *W2 = b1 + W;
    float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *h = malloc(sizeof(float) * H);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* acc = b1 */
        memcpy(acc, b1, W * sizeof(float));

        /* add embeddings */
        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            if (v < mins[j] || v > maxs[j]) continue;
            int idx = v - mins[j];
            const float *src = T + (long)(offsets[j] + idx) * W;
            for (int w = 0; w < W; w++) acc[w] += src[w];
        }

        /* ReLU */
        for (int u = 0; u < H; u++) h[u] = acc[u] > 0.0f ? acc[u] : 0.0f;

        /* output layer */
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            if (hu == 0.0f) continue;
            const float *w2u = W2 + (long)u * C;
            for (int c = 0; c < C; c++) sc[c] += hu * w2u[c];
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```