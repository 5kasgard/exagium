```hypothesis
Family: anomfeat-linear. Handcrafted 14 statistical features (mean, std, min, max, median, max |diff1|, max |diff2|, mean |diff1|, std diff1, zero-crossings of diff1, lag-1 autocorrelation, zero-crossings of signal, spike count, range) capture spike, level-shift, and frequency-change anomalies in 64-sample sinusoids. A logistic regression on these features should exceed label-linear accuracy (0.9695) and approach the 0.9880 frontier with far fewer multiply-adds (14×2 vs 64×256). Failure: dev accuracy ≤ label-linear or not within 0.005 of 0.9880.
```
```python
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

def extract_features(rec):
    x = np.frombuffer(rec, dtype=np.uint8).astype(np.float64)
    n = len(x)
    mean = x.mean()
    std = x.std(ddof=0)
    min_val = x.min()
    max_val = x.max()
    sorted_x = np.sort(x)
    median = (sorted_x[n//2 - 1] + sorted_x[n//2]) / 2.0
    diff1 = x[1:] - x[:-1]
    max_abs_diff1 = np.abs(diff1).max()
    mean_abs_diff1 = np.abs(diff1).mean()
    std_diff1 = diff1.std(ddof=0)
    zc_diff1 = np.sum(diff1[1:] * diff1[:-1] < 0)
    diff2 = x[2:] - 2*x[1:-1] + x[:-2]
    max_abs_diff2 = np.abs(diff2).max()
    xc = x - mean
    acf1 = np.sum(xc[1:] * xc[:-1]) / np.sum(xc**2)
    zc_signal = np.sum(xc[1:] * xc[:-1] < 0)
    spike_count = np.sum(x > mean + 3*std)
    range_val = max_val - min_val
    return np.array([mean, std, min_val, max_val, median,
                     max_abs_diff1, max_abs_diff2, mean_abs_diff1, std_diff1,
                     zc_diff1, acf1, zc_signal, spike_count, range_val], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    n = len(X_recs)
    F = 14
    C = card["classes"]
    X = np.zeros((n, F), dtype=np.float32)
    for i, rec in enumerate(X_recs):
        X[i] = extract_features(rec)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = X[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    magic = 0x414E4F4D
    out = struct.pack("<3i", magic, F, C)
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

static void sort_double(double *a, int n) {
    for (int i = 1; i < n; i++) {
        double key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = key;
    }
}

static void extract_features(const unsigned char *rec, float *feat) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = (double)rec[i];
    double sum = 0.0, sum2 = 0.0;
    double min_val = x[0], max_val = x[0];
    for (int i = 0; i < 64; i++) {
        sum += x[i];
        sum2 += x[i] * x[i];
        if (x[i] < min_val) min_val = x[i];
        if (x[i] > max_val) max_val = x[i];
    }
    double mean = sum / 64.0;
    double variance = sum2 / 64.0 - mean * mean;
    if (variance < 0) variance = 0;
    double std = sqrt(variance);
    double sorted[64];
    memcpy(sorted, x, 64 * sizeof(double));
    sort_double(sorted, 64);
    double median = (sorted[31] + sorted[32]) / 2.0;
    double diff1[63];
    double max_abs_diff1 = 0.0, sum_abs_diff1 = 0.0;
    for (int i = 0; i < 63; i++) {
        diff1[i] = x[i+1] - x[i];
        double ad = fabs(diff1[i]);
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
        sum_abs_diff1 += ad;
    }
    double mean_abs_diff1 = sum_abs_diff1 / 63.0;
    double sum_diff1 = 0.0, sum2_diff1 = 0.0;
    for (int i = 0; i < 63; i++) {
        sum_diff1 += diff1[i];
        sum2_diff1 += diff1[i] * diff1[i];
    }
    double mean_diff1 = sum_diff1 / 63.0;
    double var_diff1 = sum2_diff1 / 63.0 - mean_diff1 * mean_diff1;
    if (var_diff1 < 0) var_diff1 = 0;
    double std_diff1 = sqrt(var_diff1);
    int zc_diff1 = 0;
    for (int i = 1; i < 63; i++)
        if (diff1[i] * diff1[i-1] < 0) zc_diff1++;
    double max_abs_diff2 = 0.0;
    for (int i = 0; i < 62; i++) {
        double d2 = x[i+2] - 2.0*x[i+1] + x[i];
        double ad2 = fabs(d2);
        if (ad2 > max_abs_diff2) max_abs_diff2 = ad2;
    }
    double num = 0.0, den = 0.0;
    for (int i = 0; i < 64; i++) {
        double xc = x[i] - mean;
        den += xc * xc;
        if (i > 0) num += xc * (x[i-1] - mean);
    }
    double acf1 = (den == 0) ? 0.0 : num / den;
    int zc_signal = 0;
    for (int i = 1; i < 64; i++) {
        double xc = x[i] - mean;
        double xc_prev = x[i-1] - mean;
        if (xc * xc_prev < 0) zc_signal++;
    }
    int spike_count = 0;
    double threshold = mean + 3.0 * std;
    for (int i = 0; i < 64; i++)
        if (x[i] > threshold) spike_count++;
    double range_val = max_val - min_val;
    feat[0] = (float)mean;
    feat[1] = (float)std;
    feat[2] = (float)min_val;
    feat[3] = (float)max_val;
    feat[4] = (float)median;
    feat[5] = (float)max_abs_diff1;
    feat[6] = (float)max_abs_diff2;
    feat[7] = (float)mean_abs_diff1;
    feat[8] = (float)std_diff1;
    feat[9] = (float)zc_diff1;
    feat[10] = (float)acf1;
    feat[11] = (float)zc_signal;
    feat[12] = (float)spike_count;
    feat[13] = (float)range_val;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 14 || C != 2) { fprintf(stderr, "bad weights dimensions\n"); return 3; }
    long expected = 12 + 4L * F * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 3);
    const float *b = W + F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat);
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < F; f++) {
            float wf = feat[f];
            for (int c = 0; c < C; c++) scores[c] += wf * W[f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```