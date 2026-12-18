```hypothesis
Family: label-dft-linear (DFT magnitudes + linear classifier)
Why: The data are noisy sinusoids; anomalies (spikes, level shifts, frequency changes) alter the spectral content. A linear classifier on a few low‑frequency DFT magnitudes captures this efficiently. Inference uses small cosine/sine tables (16×64) and 16‑dimensional features, so cost per item is similar to label-linear.
Failure: If dev accuracy does not exceed label‑linear by at least 0.5 % (absolute), the family does not justify its added complexity.
```

```python
"""label-dft-linear: DFT magnitudes of the 64‑sample window + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

K = 16                 # number of DFT frequencies (1..K)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4446544C     # 'DFTL' little-endian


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
    assert d == 64
    C = card["classes"]
    assert C == 2

    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # dequantize: byte -> float in [-4, 4]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # precompute cos/sin tables for k=1..K, n=0..63
    n_arr = np.arange(d, dtype=np.float32)
    cos_table = np.zeros((K, d), dtype=np.float32)
    sin_table = np.zeros((K, d), dtype=np.float32)
    for k in range(1, K + 1):
        theta = 2.0 * math.pi * k * n_arr / d
        cos_table[k - 1] = np.cos(theta)
        sin_table[k - 1] = -np.sin(theta)   # so imag = sum x * sin_table

    # compute DFT magnitudes for each sample
    feats = np.zeros((n, K), dtype=np.float32)
    for i in range(n):
        x = X[i]
        re = x @ cos_table.T          # (K,)
        im = x @ sin_table.T
        feats[i] = np.sqrt(re * re + im * im)

    # standardize features
    mean = feats.mean(axis=0)
    std = feats.std(axis=0)
    std[std == 0] = 1.0
    Z = (feats - mean) / std

    # logistic regression with Adam (same as label-linear)
    rng = np.random.default_rng(SEED)
    W = np.zeros((K, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, K, C; then cos_table, sin_table, mean, std, W, b (all float32 little-endian)
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += cos_table.astype("<f4").tobytes()
    out += sin_table.astype("<f4").tobytes()
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dft-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 16 || hd[0] != 0x4446544C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K != 16 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    /* expected floats: cos_table[K*d], sin_table[K*d], mean[K], std[K], W[K*C], b[C] */
    long expected_floats = 2L * K * d + 2L * K + (long)K * C + C;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *cos_table = p; p += K * d;
    const float *sin_table = p; p += K * d;
    const float *mean = p; p += K;
    const float *std = p; p += K;
    const float *W = p; p += K * C;
    const float *b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* dequantize and compute DFT magnitudes for k=1..K */
        for (int f = 0; f < K; f++) {
            float re = 0.0f, im = 0.0f;
            const float *ct = cos_table + f * d;
            const float *st = sin_table + f * d;
            for (int n = 0; n < d; n++) {
                float xv = (xi[n] * (8.0f / 255.0f)) - 4.0f;
                re += xv * ct[n];
                im += xv * st[n];
            }
            float mag = sqrtf(re * re + im * im);
            feat[f] = (mag - mean[f]) / std[f];
        }

        /* linear classification */
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < K; f++) {
            float v = feat[f];
            for (int c = 0; c < C; c++) scores[c] += v * W[f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```