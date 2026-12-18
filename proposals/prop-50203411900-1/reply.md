```hypothesis
Family: label-diff1-linear. Anomalies (spike, level shift, frequency change) appear as sharp localized
outliers in first differences of the noisy sinusoid, while raw bytes vary strongly with phase/amplitude.
A linear model on quantized first differences (63 positions × 256 bins) directly exposes these signatures
with the same per-position lookup-table inference as label-linear (63 vs 64 tables). If dev accuracy does
not exceed label-linear, the hypothesis fails; the anomalies may need absolute level or second-difference
features instead.
```

```python
"""label-diff1-linear: Linear model on first differences of byte sequences.
Quantizes first differences to 256 bins, per-position ordinal encoding, logistic regression with Adam.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)"""
import json, math, struct, sys

import numpy as np

H = 0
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
    # First differences quantized to 0..255
    diff1 = X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16)  # (n, 63)
    Q = np.clip((diff1 + 256) >> 1, 0, 255).astype(np.uint8)
    d = Q.shape[1]  # 63
    rng = np.random.default_rng(SEED)
    enc = []
    for j in range(d):
        v = Q[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])
    Z = np.concatenate([E[Q[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape
    # Linear model (H=0): W1 (k, C), b1 (C)
    W1 = np.zeros((k, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Export per-position lookup tables T[j][q] = E_j[q] @ W1_j
    T = []
    off = 0
    for E in enc:
        T.append((E.astype(np.float32) @ W1[off:off + 1]).astype(np.float32))
        off += 1
    # Pack: magic, d, H, C, T[d][256][C], b1[C]
    out = struct.pack("<4i", 0x54424C31, d, H, C) + np.stack(T).astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-diff1-linear: Linear model on first differences.
 * ./infer weights.bin in.rec N
 * Input record: 64 bytes. Computes 63 first differences, quantizes, table lookup. */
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
    if (C < 1 || C > 256 || d != 63 || H != 0 ||
        nw != 16 + 4L * ((long)d * 256 * W + W)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float acc[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        acc[0] = b1[0]; acc[1] = b1[1];
        for (int j = 0; j < 63; j++) {
            int diff = (int)xi[j + 1] - (int)xi[j];
            int q = (diff + 256) >> 1;
            if (q < 0) q = 0; else if (q > 255) q = 255;
            const float *t = T + ((long)j * 256 + q) * 2;
            acc[0] += t[0];
            acc[1] += t[1];
        }
        unsigned char best = (acc[1] > acc[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```