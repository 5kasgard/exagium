```hypothesis
Family: label-diff-linear. Anomalies (spikes, level shifts, frequency changes) in noisy sinusoids are more salient in the first derivative. Using 63 first-difference features (quantized to 0..255) with a linear model should capture these patterns better than raw bytes, improving accuracy at nearly identical inference cost (63 subtractions + table lookups). Failure would be dev accuracy not exceeding label-linear.
```

```python
"""label-diff-linear: linear model on first differences of 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic 0x44494646 ("DIFF"), d, H=0, C; float32 T[d][256][C], b1[C]."""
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
    d_in = card["input"]["bytes"]          # 64
    C = card["classes"]                    # 2
    d = d_in - 1                           # 63 differences

    # Load raw windows
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d_in)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]

    # Compute first differences and quantize to 0..255
    diff = X_raw[:, 1:].astype(np.int16) - X_raw[:, :-1].astype(np.int16)   # shape (n, 63)
    diff = np.clip(diff, -128, 127) + 128                                  # 0..255
    X = diff.astype(np.uint8)                                              # (n, 63)

    rng = np.random.default_rng(SEED)

    # Per-feature z-scoring (ordinal encoding)
    enc = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])   # (256, 1)

    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)  # (n, 63)
    k = Z.shape[1]  # = d = 63

    # Linear model (H=0)
    W1 = np.zeros((k, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            g = sg(z @ W1 + b1)
            grads = [z.T @ g + L2 * W1, g.sum(0)]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build lookup tables T[j][256][C]
    off = 0
    T = []
    for E in enc:
        # E is (256,1), W1[off:off+1] is (1,C) -> (256,C)
        T.append((E.astype(np.float32) @ W1[off:off + 1]).astype(np.float32))
        off += 1

    # Pack weights: magic, d, H=0, C; then T[d][256][C], b1[C]
    magic = 0x44494646  # "DIFF"
    out = struct.pack("<4i", magic, d, 0, C)
    out += np.stack(T).astype("<f4").tobytes()   # (d,256,C)
    out += b1.astype("<f4").tobytes()            # (C,)

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Compute 63 first differences, quantize to 0..255,
 * linear model with per-difference lookup tables. Output: one byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x44494646) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C != 2 || d != 63) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L * d * 256 * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);          // [d][256][C]
    const float *b1 = T + (long)d * 256 * C;           // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        scores[0] = b1[0]; scores[1] = b1[1];
        for (int j = 0; j < d; j++) {
            int diff = (int)xi[j + 1] - (int)xi[j];
            int q = diff < -128 ? 0 : (diff > 127 ? 255 : diff + 128);
            const float *t = T + ((long)j * 256 + q) * C;
            scores[0] += t[0];
            scores[1] += t[1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```