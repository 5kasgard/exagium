```hypothesis
Family: label-stat — logistic regression on 16 handcrafted statistics per 64-sample window (mean, std, min, max, range, mean absolute first difference, std of first difference, mean absolute second difference, std of second difference, autocorrelation lag 1, autocorrelation lag 2, zero-crossing rate, peak count, high-frequency energy, skewness, kurtosis). Anomalies (spikes, level shifts, frequency changes) strongly affect these moments and temporal derivatives, so a linear model on them should outperform per-byte linear while using far fewer parameters (32 weights vs 16k) and less compute. Failure: dev accuracy ≤ label-linear baseline.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 rounded and clipped to 0..255  ->  x = (byte/255)*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_stats(x):  # x: (64,) float32
    n = x.shape[0]
    stats = np.zeros(16, dtype=np.float32)
    stats[0] = x.mean()
    stats[1] = x.std()
    stats[2] = x.min()
    stats[3] = x.max()
    stats[4] = stats[3] - stats[2]
    d1 = np.diff(x)
    stats[5] = np.abs(d1).mean()
    stats[6] = d1.std()
    d2 = np.diff(d1)
    stats[7] = np.abs(d2).mean()
    stats[8] = d2.std()
    # autocorr lag 1, 2
    xc = x - x.mean()
    var = xc.var() + 1e-8
    stats[9] = (xc[:-1] * xc[1:]).sum() / (n - 1) / var
    stats[10] = (xc[:-2] * xc[2:]).sum() / (n - 2) / var
    # zero-crossing rate on centered signal
    zc = ((xc[:-1] * xc[1:]) < 0).sum()
    stats[11] = zc / (n - 1)
    # peak count (local maxima)
    peaks = ((xc[1:-1] > xc[:-2]) & (xc[1:-1] > xc[2:])).sum()
    stats[12] = peaks / (n - 2)
    # high-frequency energy: sum of squared second differences
    stats[13] = (d2 ** 2).sum()
    # skewness and kurtosis
    m3 = ((xc) ** 3).mean()
    m4 = ((xc) ** 4).mean()
    std = math.sqrt(var)
    stats[14] = m3 / (std ** 3 + 1e-8)
    stats[15] = m4 / (var ** 2 + 1e-8) - 3.0
    return stats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # compute statistics for all windows
    X = np.zeros((n, 16), dtype=np.float32)
    for i in range(n):
        x = dequantize(X_bytes[i])
        X[i] = compute_stats(x)
    # standardize features (per feature)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    X = (X - mu) / sd
    # logistic regression
    rng = np.random.default_rng(SEED)
    k = 16
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights: magic, n_features, C, mu[16], sd[16], W[16*C], b[C] (all float32 little-endian)
    out = struct.pack("<3i", MAGIC, 16, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 12 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], C = hd[2];
    if (D != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (D + D + D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + D;
    const float *W = sd + D;
    const float *b = W + D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float stats[16];
    float scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // dequantize and compute stats
        float vals[64];
        for (int j = 0; j < 64; j++) vals[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        // mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += vals[j];
        float mean = sum / 64.0f;
        // std, min, max
        float var = 0.0f, minv = vals[0], maxv = vals[0];
        for (int j = 0; j < 64; j++) {
            float d = vals[j] - mean;
            var += d * d;
            if (vals[j] < minv) minv = vals[j];
            if (vals[j] > maxv) maxv = vals[j];
        }
        var /= 64.0f;
        float std = sqrtf(var + 1e-8f);
        stats[0] = mean;
        stats[1] = std;
        stats[2] = minv;
        stats[3] = maxv;
        stats[4] = maxv - minv;
        // first differences
        float d1[63];
        float sum_abs_d1 = 0.0f, sum_d1 = 0.0f, sum_d1_sq = 0.0f;
        for (int j = 0; j < 63; j++) {
            d1[j] = vals[j+1] - vals[j];
            sum_abs_d1 += fabsf(d1[j]);
            sum_d1 += d1[j];
            sum_d1_sq += d1[j] * d1[j];
        }
        float mean_d1 = sum_d1 / 63.0f;
        stats[5] = sum_abs_d1 / 63.0f;
        stats[6] = sqrtf(fmaxf(0.0f, sum_d1_sq / 63.0f - mean_d1 * mean_d1));
        // second differences
        float d2[62];
        float sum_abs_d2 = 0.0f, sum_d2 = 0.0f, sum_d2_sq = 0.0f;
        for (int j = 0; j < 62; j++) {
            d2[j] = d1[j+1] - d1[j];
            sum_abs_d2 += fabsf(d2[j]);
            sum_d2 += d2[j];
            sum_d2_sq += d2[j] * d2[j];
        }
        float mean_d2 = sum_d2 / 62.0f;
        stats[7] = sum_abs_d2 / 62.0f;
        stats[8] = sqrtf(fmaxf(0.0f, sum_d2_sq / 62.0f - mean_d2 * mean_d2));
        // autocorr lag 1, 2
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = vals[j] - mean;
        float ac1 = 0.0f, ac2 = 0.0f;
        for (int j = 0; j < 63; j++) ac1 += xc[j] * xc[j+1];
        for (int j = 0; j < 62; j++) ac2 += xc[j] * xc[j+2];
        stats[9] = ac1 / 63.0f / var;
        stats[10] = ac2 / 62.0f / var;
        // zero-crossing rate
        int zc = 0;
        for (int j = 0; j < 63; j++) if (xc[j] * xc[j+1] < 0) zc++;
        stats[11] = zc / 63.0f;
        // peak count
        int peaks = 0;
        for (int j = 1; j < 63; j++) if (xc[j] > xc[j-1] && xc[j] > xc[j+1]) peaks++;
        stats[12] = peaks / 62.0f;
        // high-frequency energy
        stats[13] = sum_d2_sq;
        // skewness and kurtosis
        float m3 = 0.0f, m4 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = xc[j];
            m3 += d * d * d;
            m4 += d * d * d * d;
        }
        m3 /= 64.0f;
        m4 /= 64.0f;
        stats[14] = m3 / (std * std * std + 1e-8f);
        stats[15] = m4 / (var * var + 1e-8f) - 3.0f;
        // standardize
        for (int f = 0; f < 16; f++) stats[f] = (stats[f] - mu[f]) / sd[f];
        // linear scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < 16; f++) {
            for (int c = 0; c < C; c++) scores[c] += stats[f] * W[f * C + c];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```