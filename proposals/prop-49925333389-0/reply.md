```hypothesis
Family: label-temporal (linear on raw + delta + delta-delta features). Anomalies (spike, level shift, frequency change) manifest as outliers in first/second differences. Adding these 128 temporal features to the 64 raw z-scored bytes gives a linear model rich enough to detect all three anomaly types without hidden layers. If dev accuracy doesn't beat label-linear by >1%, the hypothesis fails.
```
```python
"""label-temporal: linear classifier on raw + delta + delta-delta features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports same table format as label-linear (magic 0x54424C31) but with d=192 input bytes:
bytes 0..63: raw, 64..127: delta (clipped), 128..191: delta-delta (clipped)."""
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
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_raw.shape
    assert d == 64

    # Build temporal features: raw (64) + delta (64) + delta2 (64) = 192
    X = X_raw.astype(np.float32)
    delta = np.zeros((n, d), np.float32)
    delta[:, 1:] = X[:, 1:] - X[:, :-1]
    delta2 = np.zeros((n, d), np.float32)
    delta2[:, 1:] = delta[:, 1:] - delta[:, :-1]
    # Clip to reasonable range for quantization later
    delta = np.clip(delta + 128, 0, 255).astype(np.uint8)
    delta2 = np.clip(delta2 + 128, 0, 255).astype(np.uint8)
    X_aug = np.concatenate([X_raw, delta, delta2], axis=1)  # (n, 192)

    rng = np.random.default_rng(SEED)
    enc = []
    for j in range(192):
        v = X_aug[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])
    Z = np.concatenate([E[X_aug[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape

    W1 = np.zeros((k, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sg(S):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = sg(z @ W1 + b1)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export as per-byte lookup tables for d=192
    off, T = 0, []
    for E in enc:
        T.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    out = struct.pack("<4i", 0x54424C31, 192, 0, C) + np.stack(T).astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-temporal infer: linear on raw+delta+delta-delta (192 bytes).
 * Input records are 64 bytes; we expand to 192 on the fly. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (d != 192 || C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int w = 0; w < W; w++) acc[w] = b1[w];

        // raw bytes 0..63
        for (int j = 0; j < 64; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        // delta bytes 64..127: xi[j] - xi[j-1] + 128, clipped
        for (int j = 0; j < 64; j++) {
            int val = (j == 0) ? 128 : xi[j] - xi[j-1] + 128;
            if (val < 0) val = 0; else if (val > 255) val = 255;
            const float *t = T + ((long)(64 + j) * 256 + val) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        // delta-delta bytes 128..191: (xi[j]-xi[j-1]) - (xi[j-1]-xi[j-2]) + 128, clipped
        for (int j = 0; j < 64; j++) {
            int val;
            if (j == 0) val = 128;
            else if (j == 1) val = (xi[1] - xi[0]) - 0 + 128;
            else val = (xi[j] - xi[j-1]) - (xi[j-1] - xi[j-2]) + 128;
            if (val < 0) val = 0; else if (val > 255) val = 255;
            const float *t = T + ((long)(128 + j) * 256 + val) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```