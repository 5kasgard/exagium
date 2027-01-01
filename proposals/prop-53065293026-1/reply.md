```hypothesis
Family: label-diff — linear model on raw bytes plus first differences.
Why: Anomalies (spike, level shift, frequency change) manifest in temporal derivatives; first differences capture these efficiently.
Failure: If dev accuracy ≤ label-linear (≈0.90) or inference cost > 2× label-linear.
```
```python
"""label-diff: linear on raw bytes + first differences (ordinal z-scored).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic=0x44494646 ('DIFF'), d=64, C=2, d1=63
  T_raw[d][256][C] float32   # per-position byte lookup (z-scored * weight)
  b[C] float32
  mu_diff[d1] float32        # mean of diff per position
  sd_diff[d1] float32        # std of diff per position
  W_diff[d1][C] float32      # weight for normalized diff
"""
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
    d = X.shape[1]
    C = card["classes"]
    d1 = d - 1

    # first differences (int16 to avoid overflow)
    D = X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16)

    # normalization stats
    mu_raw = X.mean(axis=0).astype(np.float32)
    sd_raw = X.std(axis=0).astype(np.float32)
    sd_raw[sd_raw == 0] = 1.0
    mu_diff = D.mean(axis=0).astype(np.float32)
    sd_diff = D.std(axis=0).astype(np.float32)
    sd_diff[sd_diff == 0] = 1.0

    # normalized features
    Z_raw = ((X - mu_raw) / sd_raw).astype(np.float32)          # (n, d)
    Z_diff = ((D - mu_diff) / sd_diff).astype(np.float32)        # (n, d1)
    Z = np.concatenate([Z_raw, Z_diff], axis=1)                  # (n, d+d1)
    n, k = Z.shape

    # linear weights
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # split weights
    W_raw = W[:d]          # (d, C)
    W_diff = W[d:]         # (d1, C)

    # build per-byte lookup tables for raw positions: T_raw[j, v, c] = ((v - mu_raw[j]) / sd_raw[j]) * W_raw[j, c]
    v_arr = np.arange(256, dtype=np.float32)
    T_raw = np.empty((d, 256, C), dtype=np.float32)
    for j in range(d):
        norm = (v_arr - mu_raw[j]) / sd_raw[j]          # (256,)
        T_raw[j] = norm[:, None] * W_raw[j]             # (256, C)

    # write weights.bin
    magic = 0x44494646  # 'DIFF'
    header = struct.pack("<4i", magic, d, C, d1)
    out = bytearray()
    out += header
    out += T_raw.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += mu_diff.astype("<f4").tobytes()
    out += sd_diff.astype("<f4").tobytes()
    out += W_diff.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-diff inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights layout (little-endian):
 *   int32 magic=0x44494646, d=64, C=2, d1=63
 *   float32 T_raw[d][256][C]
 *   float32 b[C]
 *   float32 mu_diff[d1], sd_diff[d1]
 *   float32 W_diff[d1][C]
 */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x44494646) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], d1 = hd[3];
    if (d != 64 || C != 2 || d1 != 63) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 16
        + (size_t)d * 256 * C * 4
        + (size_t)C * 4
        + (size_t)d1 * 4 * 2
        + (size_t)d1 * C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *T_raw = p; p += (size_t)d * 256 * C;
    const float *b = p; p += C;
    const float *mu_diff = p; p += d1;
    const float *sd_diff = p; p += d1;
    const float *W_diff = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        score[0] = b[0]; score[1] = b[1];

        // raw byte contributions
        for (int j = 0; j < d; j++) {
            const float *t = T_raw + ((size_t)j * 256 + xi[j]) * C;
            score[0] += t[0];
            score[1] += t[1];
        }

        // first difference contributions
        for (int j = 0; j < d1; j++) {
            int diff = xi[j + 1] - xi[j];
            float nd = (diff - mu_diff[j]) / sd_diff[j];
            const float *w = W_diff + (size_t)j * C;
            score[0] += nd * w[0];
            score[1] += nd * w[1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```