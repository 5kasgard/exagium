```hypothesis
Family: label-statlinear. Anomalies (spikes, level shifts, frequency changes) in 64-sample windows manifest as distinct statistical deviations (mean, variance, range, derivative extremes). A linear model on 8 hand-crafted statistics captures these non-linear patterns with far fewer parameters and lower inference cost than a raw linear model on 64 bytes. Failure if dev accuracy does not exceed label-linear or if inference cost per item is higher due to statistic computation overhead.
```

```python
"""label-statlinear: linear model on 8 hand-crafted statistics per 64-byte window.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_STATS = 8
MAGIC = 0x53544C31  # 'STL1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_stats(X):
    # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float32)
    stats = np.zeros((n, N_STATS), dtype=np.float32)
    stats[:, 0] = x.mean(axis=1)                       # mean
    stats[:, 1] = x.std(axis=1)                        # std
    stats[:, 2] = x.min(axis=1)                        # min
    stats[:, 3] = x.max(axis=1)                        # max
    stats[:, 4] = stats[:, 3] - stats[:, 2]            # range
    diff = np.abs(x[:, 1:] - x[:, :-1])                # (n, 63)
    stats[:, 5] = diff.mean(axis=1)                    # mean abs diff
    stats[:, 6] = diff.max(axis=1)                     # max abs diff
    diff2 = np.abs(x[:, 2:] - 2*x[:, 1:-1] + x[:, :-2])# (n, 62)
    stats[:, 7] = diff2.mean(axis=1)                   # mean abs second diff
    return stats

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Compute statistics
    X = compute_stats(X_raw)
    n, d = X.shape
    assert d == N_STATS

    # Normalize statistics
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = np.zeros((d, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            g = softmax_grad(scores, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Save weights
    out = struct.pack("<3i", MAGIC, N_STATS, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-statlinear infer: ./infer weights.bin in.rec N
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

static void compute_stats(const unsigned char *x, float *stats) {
    float sum = 0.0f, sum2 = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float variance = sum2 / 64.0f - mean * mean;
    float std = variance > 0.0f ? sqrtf(variance) : 0.0f;
    stats[0] = mean;
    stats[1] = std;
    stats[2] = minv;
    stats[3] = maxv;
    stats[4] = maxv - minv;

    float mean_abs_diff = 0.0f, max_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = fabsf((float)x[i+1] - (float)x[i]);
        mean_abs_diff += d;
        if (d > max_abs_diff) max_abs_diff = d;
    }
    stats[5] = mean_abs_diff / 63.0f;
    stats[6] = max_abs_diff;

    float mean_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = fabsf((float)x[i+2] - 2.0f*(float)x[i+1] + (float)x[i]);
        mean_abs_diff2 += d;
    }
    stats[7] = mean_abs_diff2 / 62.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x53544C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nstats = hd[1], C = hd[2];
    if (nstats != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    float *ptr = (float *)(hd + 3);
    float *mu = ptr; ptr += nstats;
    float *sd = ptr; ptr += nstats;
    float *W = ptr; ptr += nstats * C;
    float *b = ptr;
    long expected = 12 + (long)nstats * 4 * 2 + (long)nstats * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float stats[8], norm_stats[8], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_stats(xi, stats);
        for (int j = 0; j < 8; j++) {
            float s = sd[j];
            norm_stats[j] = s > 0.0f ? (stats[j] - mu[j]) / s : 0.0f;
        }
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < 8; j++) {
            scores[0] += norm_stats[j] * W[j * C + 0];
            scores[1] += norm_stats[j] * W[j * C + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```