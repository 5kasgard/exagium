```hypothesis
Family: label-tsfeat (time-series feature extractor + linear classifier).
Why: The anomaly signal (spike, level shift, frequency change) in a 64-sample quantized sinusoid is
     well-captured by a handful of hand-crafted statistics (mean, std, range, first/second difference
     moments, zero-crossing rate). A linear model on 10 normalized features is extremely fast at
     inference (≈ 10× fewer FLOPs than label-linear) and avoids the 64×256 lookup tables, so it
     should match or beat label-linear accuracy at lower CPU cost.
Failure signal: If dev accuracy is below label-linear (≈90 %) or instructions/item exceed label-linear.
```

```python
"""label-tsfeat: time-series feature extractor + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Features (10): mean, std, max, min, range, mean|Δ|, max|Δ|, mean|Δ²|, zero-crossing rate of Δ, last-first.
Linear softmax trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs≤100)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54465354   # "TSFT"
N_FEAT = 10
N_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):   # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    f[:, 0] = x.mean(axis=1)                         # mean
    f[:, 1] = x.std(axis=1)                          # std
    f[:, 2] = x.max(axis=1)                          # max
    f[:, 3] = x.min(axis=1)                          # min
    f[:, 4] = f[:, 2] - f[:, 3]                      # range
    d1 = np.diff(x, axis=1)                          # (n, 63)
    ad1 = np.abs(d1)
    f[:, 5] = ad1.mean(axis=1)                       # mean |Δ|
    f[:, 6] = ad1.max(axis=1)                        # max |Δ|
    d2 = np.diff(d1, axis=1)                         # (n, 62)
    f[:, 7] = np.abs(d2).mean(axis=1)                # mean |Δ²|
    # zero-crossing rate of first differences
    sign = np.sign(d1)
    zc = ((sign[:, :-1] * sign[:, 1:]) < 0).sum(axis=1) / 62.0
    f[:, 8] = zc
    f[:, 9] = x[:, -1] - x[:, 0]                     # last - first
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    F = compute_features(X_bytes)          # (n, 10)
    rng = np.random.default_rng(SEED)

    # normalize features on training set
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)

    n, k = Z.shape
    W = np.zeros((k, N_CLASSES), np.float32)
    b = np.zeros(N_CLASSES, np.float32)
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

    # pack weights.bin: magic, n_feat, n_classes, mu[10], sd[10], W[10*2], b[2]
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASSES)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tsfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x54465354) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_classes = hd[2];
    if (n_feat != 10 || n_classes != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (n_feat * 2 + n_feat * n_classes + n_classes);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + n_feat;
    const float *W  = sd + n_feat;
    const float *b  = W + n_feat * n_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* compute 10 features */
        float sum = 0, sum2 = 0, maxv = 0, minv = 255;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean * mean);
        feat[0] = mean;
        feat[1] = std;
        feat[2] = maxv;
        feat[3] = minv;
        feat[4] = maxv - minv;

        float mean_ad1 = 0, max_ad1 = 0, mean_ad2 = 0;
        int zc = 0;
        float prev_d1 = 0;
        for (int j = 0; j < 63; j++) {
            float d1 = xi[j+1] - xi[j];
            float ad1 = fabsf(d1);
            mean_ad1 += ad1;
            if (ad1 > max_ad1) max_ad1 = ad1;
            if (j > 0) {
                float d2 = d1 - prev_d1;
                mean_ad2 += fabsf(d2);
                if (d1 * prev_d1 < 0) zc++;
            }
            prev_d1 = d1;
        }
        feat[5] = mean_ad1 / 63.0f;
        feat[6] = max_ad1;
        feat[7] = mean_ad2 / 62.0f;
        feat[8] = zc / 62.0f;
        feat[9] = xi[63] - xi[0];

        /* normalize and linear score */
        for (int c = 0; c < 2; c++) score[c] = b[c];
        for (int f = 0; f < 10; f++) {
            float nf = (feat[f] - mu[f]) / sd[f];
            for (int c = 0; c < 2; c++) score[c] += nf * W[f * 2 + c];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```