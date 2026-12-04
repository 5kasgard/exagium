```hypothesis
Family: label-mlp2s (two-hidden-layer MLP, 8→8 ReLU units, 682 params). The 8x8 optdigits pixels have local spatial structure that a single linear layer misses; two narrow ReLU layers can compose simple edge/curve detectors then combine them, beating label-linear (0.9613) with fewer multiply-adds (656 vs 1184) than label-mlp16. If dev accuracy ≤ 0.965 or Ir/item > 6000, the family does not justify itself.
```

```python
"""Two-hidden-layer MLP (8→8 ReLU) for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x4D4C5032, d, H1, H2, C; float32 W1[d][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]."""
import json, math, struct, sys

import numpy as np

H1, H2 = 8, 8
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
    d = X.shape[1]

    rng = np.random.default_rng(SEED)

    # Ordinal z-score normalization per feature (all features are ordinal)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd).astype(np.float32)

    n, k = Z.shape
    assert k == d

    # Xavier init for ReLU: sqrt(2 / fan_in)
    W1 = (rng.normal(0, math.sqrt(2.0 / d), (d, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            m = len(yy)

            # Forward
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0, dtype=np.float32)
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0, dtype=np.float32)
            logits = h2 @ W3 + b3

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(m), yy] -= 1.0
            probs /= m

            # Backward
            g3 = probs
            gW3 = h2.T @ g3 + L2 * W3
            gb3 = g3.sum(axis=0)

            gh2 = g3 @ W3.T
            gh2[a2 <= 0] = 0.0
            gW2 = h1.T @ gh2 + L2 * W2
            gb2 = gh2.sum(axis=0)

            gh1 = gh2 @ W2.T
            gh1[a1 <= 0] = 0.0
            gW1 = z.T @ gh1 + L2 * W1
            gb1 = gh1.sum(axis=0)

            grads = [gW1, gb1, gW2, gb2, gW3, gb3]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: magic, d, H1, H2, C; then all arrays in order (float32 little-endian)
    magic = 0x4D4C5032  # "MLP2"
    header = struct.pack("<5i", magic, d, H1, H2, C)
    blob = header
    for p in params:
        blob += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* Two-hidden-layer MLP (8→8 ReLU) for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0..9). */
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256 || H1 != 8 || H2 != 8) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *W1 = p; p += (long)d * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (long)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (long)H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1_buf = malloc(sizeof(float) * H1);
    float *h2_buf = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Layer 1: h1 = ReLU(x @ W1 + b1)
        for (int j = 0; j < H1; j++) {
            float sum = b1[j];
            for (int ii = 0; ii < d; ii++) sum += xi[ii] * W1[(long)ii * H1 + j];
            h1_buf[j] = sum > 0.0f ? sum : 0.0f;
        }

        // Layer 2: h2 = ReLU(h1 @ W2 + b2)
        for (int j = 0; j < H2; j++) {
            float sum = b2[j];
            for (int ii = 0; ii < H1; ii++) sum += h1_buf[ii] * W2[(long)ii * H2 + j];
            h2_buf[j] = sum > 0.0f ? sum : 0.0f;
        }

        // Output: logits = h2 @ W3 + b3
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int ii = 0; ii < H2; ii++) sum += h2_buf[ii] * W3[(long)ii * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```