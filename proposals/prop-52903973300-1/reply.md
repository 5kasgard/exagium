```hypothesis
Family: diffstat (temporal difference statistics + logistic regression). The anomaly types (spike, level shift, frequency change) create distinctive signatures in differences, local statistics, and autocorrelation. A compact 46-feature vector (global stats, 1st/2nd diff moments, 8-window local stats, 4 autocorrelations, zero-crossings, peak count) fed to a regularized logistic regression should capture these patterns with far fewer operations than a CNN. If dev accuracy is below ~0.97, the features are insufficient for the anomaly morphologies.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 46  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):
    # X: (n, 64) uint8
    n = X.shape[0]
    feat = np.zeros((n, F), dtype=np.float32)
    x = X.astype(np.float32)
    for i in range(n):
        xi = x[i]
        f = feat[i]
        p = 0
        # global stats
        f[p] = xi.mean(); p += 1
        f[p] = xi.std(); p += 1
        f[p] = xi.min(); p += 1
        f[p] = xi.max(); p += 1
        f[p] = np.median(xi); p += 1
        # first differences
        d1 = xi[1:] - xi[:-1]  # 63
        f[p] = d1.mean(); p += 1
        f[p] = d1.std(); p += 1
        f[p] = d1.min(); p += 1
        f[p] = d1.max(); p += 1
        f[p] = np.abs(d1).max(); p += 1
        # kurtosis-like: mean(d1^4) / (std^4 + eps)
        var = d1.var()
        f[p] = (d1**4).mean() / (var*var + 1e-6); p += 1
        # second differences
        d2 = d1[1:] - d1[:-1]  # 62
        f[p] = d2.mean(); p += 1
        f[p] = d2.std(); p += 1
        f[p] = d2.min(); p += 1
        f[p] = d2.max(); p += 1
        f[p] = np.abs(d2).max(); p += 1
        # local window stats (8 windows of 8)
        for w in range(8):
            win = xi[w*8:(w+1)*8]
            f[p] = win.mean(); p += 1
            f[p] = win.std(); p += 1
            f[p] = win.max() - win.min(); p += 1
        # autocorrelations at lags 1,2,4,8
        xm = xi - xi.mean()
        denom = np.dot(xm, xm) + 1e-6
        for lag in (1, 2, 4, 8):
            f[p] = np.dot(xm[:-lag], xm[lag:]) / denom; p += 1
        # zero crossings of d1
        zc = np.sum((d1[:-1] * d1[1:]) < 0)
        f[p] = float(zc); p += 1
        # peak count on x
        peaks = np.sum((xi[1:-1] > xi[:-2]) & (xi[1:-1] > xi[2:]))
        f[p] = float(peaks); p += 1
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    Z = compute_features(X_bytes)  # (n, F)
    # normalize features using training stats
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    n, k = Z.shape
    assert k == F
    rng = np.random.default_rng(SEED)
    # logistic regression weights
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
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # weights file: magic, F, C, mu[F], sd[F], W[F*C], b[C]
    magic = 0x44465354  # "DFST"
    out = struct.pack("<3i", magic, F, C)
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

static float median_of_8(float *a) {
    // simple sort for 8 elements
    for (int i = 1; i < 8; i++) {
        float key = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; }
        a[j + 1] = key;
    }
    return 0.5f * (a[3] + a[4]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x44465354) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hdr[1], C = hdr[2];
    if (F != 46 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L * (2L * F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mu = (const float *)(hdr + 3);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[46];
    float win[8];
    float logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        int p = 0;
        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        // global stats
        float sum = 0, sum2 = 0, xmin = 255, xmax = 0;
        for (int j = 0; j < 64; j++) {
            float v = xf[j]; sum += v; sum2 += v*v;
            if (v < xmin) xmin = v; if (v > xmax) xmax = v;
        }
        float mean = sum / 64.0f;
        feat[p++] = mean;
        feat[p++] = sqrtf(sum2 / 64.0f - mean * mean);
        feat[p++] = xmin;
        feat[p++] = xmax;
        // median
        memcpy(win, xf, 64 * sizeof(float));
        // sort all 64 for median? too slow. Use 8-window medians? No, spec says global median.
        // Quick select for median of 64
        float tmp[64]; memcpy(tmp, xf, 64*sizeof(float));
        for (int a = 1; a < 64; a++) { float key = tmp[a]; int b = a-1; while (b>=0 && tmp[b]>key) { tmp[b+1]=tmp[b]; b--; } tmp[b+1]=key; }
        feat[p++] = 0.5f * (tmp[31] + tmp[32]);
        // first differences
        float d1[63];
        float d1_sum = 0, d1_sum2 = 0, d1_min = 1e9, d1_max = -1e9, d1_maxabs = 0, d1_4 = 0;
        for (int j = 0; j < 63; j++) {
            float v = xf[j+1] - xf[j];
            d1[j] = v;
            d1_sum += v; d1_sum2 += v*v;
            if (v < d1_min) d1_min = v; if (v > d1_max) d1_max = v;
            float av = fabsf(v); if (av > d1_maxabs) d1_maxabs = av;
            d1_4 += v*v*v*v;
        }
        float d1_mean = d1_sum / 63.0f;
        float d1_var = d1_sum2 / 63.0f - d1_mean * d1_mean;
        feat[p++] = d1_mean;
        feat[p++] = sqrtf(d1_var > 0 ? d1_var : 0);
        feat[p++] = d1_min;
        feat[p++] = d1_max;
        feat[p++] = d1_maxabs;
        feat[p++] = (d1_var > 1e-6f) ? (d1_4 / 63.0f) / (d1_var * d1_var) : 0.0f;
        // second differences
        float d2_sum = 0, d2_sum2 = 0, d2_min = 1e9, d2_max = -1e9, d2_maxabs = 0;
        for (int j = 0; j < 62; j++) {
            float v = d1[j+1] - d1[j];
            d2_sum += v; d2_sum2 += v*v;
            if (v < d2_min) d2_min = v; if (v > d2_max) d2_max = v;
            float av = fabsf(v); if (av > d2_maxabs) d2_maxabs = av;
        }
        float d2_mean = d2_sum / 62.0f;
        float d2_var = d2_sum2 / 62.0f - d2_mean * d2_mean;
        feat[p++] = d2_mean;
        feat[p++] = sqrtf(d2_var > 0 ? d2_var : 0);
        feat[p++] = d2_min;
        feat[p++] = d2_max;
        feat[p++] = d2_maxabs;
        // local windows
        for (int w = 0; w < 8; w++) {
            float wsum = 0, wsum2 = 0, wmin = 255, wmax = 0;
            for (int j = 0; j < 8; j++) {
                float v = xf[w*8 + j];
                wsum += v; wsum2 += v*v;
                if (v < wmin) wmin = v; if (v > wmax) wmax = v;
            }
            feat[p++] = wsum / 8.0f;
            feat[p++] = sqrtf(wsum2 / 8.0f - feat[p-1]*feat[p-1]);
            feat[p++] = wmax - wmin;
        }
        // autocorrelations
        float xm[64];
        float denom = 0;
        for (int j = 0; j < 64; j++) { xm[j] = xf[j] - mean; denom += xm[j] * xm[j]; }
        denom += 1e-6f;
        int lags[4] = {1, 2, 4, 8};
        for (int li = 0; li < 4; li++) {
            int L = lags[li];
            float num = 0;
            for (int j = 0; j < 64 - L; j++) num += xm[j] * xm[j + L];
            feat[p++] = num / denom;
        }
        // zero crossings of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0) zc++;
        feat[p++] = (float)zc;
        // peak count on x
        int peaks = 0;
        for (int j = 1; j < 63; j++) if (xf[j] > xf[j-1] && xf[j] > xf[j+1]) peaks++;
        feat[p++] = (float)peaks;
        // normalize and classify
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - mu[j]) / sd[j];
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) sum += feat[j] * W[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```