```hypothesis
Family: label-histogram-linear. Anomalies (spike, level shift, frequency change) alter the distribution of byte values and first differences in a 64-sample window. A logistic regression on 256-bin value histograms and 256-bin clipped-difference histograms (512 features) captures these distributional shifts better than per-byte z-scoring. If dev accuracy does not exceed label-linear, the hypothesis fails.
```
```python
"""label-histogram-linear: logistic regression on value and difference histograms.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x48495354  # 'HIST'
D_FEAT = 512        # 256 value hist + 256 diff hist (clipped to [-128,127])
H = 0
C = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def featurize(recs, d_bytes):
    n = len(recs)
    X = np.zeros((n, D_FEAT), dtype=np.float32)
    for i, r in enumerate(recs):
        arr = np.frombuffer(r, dtype=np.uint8)
        # value histogram
        hist_val = np.bincount(arr, minlength=256).astype(np.float32)
        # first-difference histogram (clipped to [-128,127], shifted by 128)
        diff = np.diff(arr.astype(np.int16))
        diff = np.clip(diff, -128, 127) + 128
        hist_diff = np.bincount(diff, minlength=256).astype(np.float32)
        # normalize by window length (64)
        X[i, :256] = hist_val / d_bytes
        X[i, 256:] = hist_diff / d_bytes
    return X

def main():
    card = json.load(open(sys.argv[1]))
    d_bytes = card["input"]["bytes"]
    recs_train = records(sys.argv[2])
    recs_key = records(sys.argv[3])
    X = featurize(recs_train, d_bytes)
    y = np.array([r[0] for r in recs_key], dtype=np.int64)
    n, k = X.shape
    assert k == D_FEAT

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights: magic, d, H, C; then W (k*C floats), b (C floats)
    out = struct.pack("<4i", MAGIC, D_FEAT, H, C)
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-histogram-linear infer.c
 * ./infer weights.bin in.rec N
 * Reads N records of 64 bytes, computes value & diff histograms, runs linear model. */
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
    if (nw < 16 || hd[0] != 0x48495354) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 512 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[512], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // zero features
        for (int f = 0; f < 512; f++) feat[f] = 0.0f;

        // value histogram (first 256)
        for (int j = 0; j < 64; j++) feat[xi[j]] += 1.0f/64.0f;

        // diff histogram (next 256)
        for (int j = 0; j < 63; j++) {
            int diff = (int)xi[j+1] - (int)xi[j];
            if (diff < -128) diff = -128;
            else if (diff > 127) diff = 127;
            feat[256 + diff + 128] += 1.0f/64.0f;
        }

        // linear scores
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < 512; f++) {
            float xf = feat[f];
            score[0] += xf * W[(long)f * 2 + 0];
            score[1] += xf * W[(long)f * 2 + 1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```