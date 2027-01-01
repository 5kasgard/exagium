```hypothesis
Family: label-stat — per-window statistics + logistic regression.
Why: Anomalies (spike, level shift, frequency change) create distinct deviations in temporal statistics (max diff, variance, autocorrelation) that per-byte linear models miss. Computing 8 cheap statistics per 64-byte window captures the time-series structure; a linear classifier on these features should beat label-linear's per-byte z-scoring at far lower inference cost (O(64) vs O(64*256) table lookups).
Failure signal: dev accuracy ≤ label-linear baseline, or inference cost ≥ 2× label-linear.
```
```python
"""label-stat: per-window statistics + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic(0x53544154), d=64, nfeat=8, C=2; float32 W[nfeat][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NFEAT = 8  # mean, var, range, max|diff1|, max|diff2|, zero_cross, acf1, energy

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_stats(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, NFEAT), dtype=np.float32)
    x = X.astype(np.float32)
    # mean
    f[:, 0] = x.mean(axis=1)
    # variance
    f[:, 1] = x.var(axis=1)
    # range
    f[:, 2] = x.max(axis=1) - x.min(axis=1)
    # first diff
    d1 = np.diff(x, axis=1)
    f[:, 3] = np.abs(d1).max(axis=1)
    # second diff
    d2 = np.diff(d1, axis=1)
    f[:, 4] = np.abs(d2).max(axis=1)
    # zero crossings of d1
    f[:, 5] = ((d1[:, :-1] * d1[:, 1:]) < 0).sum(axis=1)
    # autocorrelation at lag 1
    xm = x - x.mean(axis=1, keepdims=True)
    num = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-8
    f[:, 6] = num / den
    # energy (sum of squares)
    f[:, 7] = (x * x).sum(axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X.shape[1] == 64 and C == 2

    F = compute_stats(X)
    # standardize features on training data
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)

    n, k = Z.shape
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
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            P = np.exp(logits)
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

    # Export: magic, d, nfeat, C, mu[nfeat], sd[nfeat], W[nfeat][C], b[C]
    out = struct.pack("<4i", 0x53544154, 64, NFEAT, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-stat: ./infer weights.bin in.rec N
 * Input: 64-byte windows. Compute 8 statistics, standardize, linear classification.
 * Output: one byte per record (class 0 or 1). */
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
    if (nw < 4 * 4 + 8 * 4 * 2 + 8 * 4 + 2 * 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x53544154) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], nfeat = hd[2], C = hd[3];
    if (d != 64 || nfeat != 8 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    float *mu = (float *)(hd + 4);
    float *sd = mu + nfeat;
    float *W = sd + nfeat;
    float *b = W + (long)nfeat * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Compute 8 statistics
        float sum = 0.0f, sum2 = 0.0f;
        float minv = 255.0f, maxv = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = xi[j];
            sum += v; sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / d;
        float var = sum2 / d - mean * mean;

        float max_d1 = 0.0f, max_d2 = 0.0f;
        float prev_d1 = 0.0f;
        int zero_cross = 0;
        float acf_num = 0.0f, acf_den = 0.0f;
        float x_prev = xi[0] - mean;
        acf_den += x_prev * x_prev;

        for (int j = 1; j < d; j++) {
            float x_curr = xi[j] - mean;
            float d1 = x_curr - (xi[j - 1] - mean);
            float ad1 = fabsf(d1);
            if (ad1 > max_d1) max_d1 = ad1;
            if (j >= 2) {
                float d2 = d1 - prev_d1;
                float ad2 = fabsf(d2);
                if (ad2 > max_d2) max_d2 = ad2;
            }
            if (j >= 2 && d1 * prev_d1 < 0.0f) zero_cross++;
            prev_d1 = d1;

            acf_num += x_prev * x_curr;
            acf_den += x_curr * x_curr;
            x_prev = x_curr;
        }
        float acf1 = (acf_den > 0.0f) ? acf_num / acf_den : 0.0f;
        float energy = sum2;

        // Features: mean, var, range, max|d1|, max|d2|, zero_cross, acf1, energy
        float feat[8] = {mean, var, maxv - minv, max_d1, max_d2, (float)zero_cross, acf1, energy};

        // Standardize and compute logits
        float logits[2] = {b[0], b[1]};
        for (int f = 0; f < 8; f++) {
            float z = (feat[f] - mu[f]) / sd[f];
            logits[0] += z * W[f * 2 + 0];
            logits[1] += z * W[f * 2 + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```