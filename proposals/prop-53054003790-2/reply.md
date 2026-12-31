```hypothesis
Family: label-anomfeat-linear. Handcrafted time-series features (mean, std, half-window differences, max absolute difference, zero-crossings, etc.) capture the three anomaly types (spike, level shift, frequency change) better than raw bytes. A logistic regression on these features should exceed label-linear accuracy (0.9695) with far fewer instructions per item. If dev accuracy stays below 0.97 or inference cost exceeds 5000 instructions/item, the approach fails.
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

def bytes_to_float(arr):
    # inverse of (x+4)/8*255 clipped to 0..255
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(X_float):
    # X_float: (n, 64)
    n = X_float.shape[0]
    feats = np.zeros((n, 10), dtype=np.float32)
    for i in range(n):
        x = X_float[i]
        feats[i, 0] = x.mean()
        feats[i, 1] = x.std()
        feats[i, 2] = x.max() - x.min()
        half = 32
        feats[i, 3] = x[:half].mean() - x[half:].mean()
        feats[i, 4] = x[:half].std() - x[half:].std()
        diff = np.diff(x)
        feats[i, 5] = np.abs(diff).max()
        feats[i, 6] = np.abs(diff).mean()
        # zero crossings of diff (sign changes)
        signs = np.sign(diff)
        # ignore zeros
        signs = signs[signs != 0]
        if len(signs) > 1:
            feats[i, 7] = np.sum(signs[:-1] * signs[1:] < 0)
        else:
            feats[i, 7] = 0
        # second difference energy
        diff2 = np.diff(diff)
        feats[i, 8] = (diff2 ** 2).sum()
        # robust spike count: |x - median| > 3 * MAD
        med = np.median(x)
        mad = np.median(np.abs(x - med))
        if mad > 0:
            feats[i, 9] = np.sum(np.abs(x - med) > 3 * mad)
        else:
            feats[i, 9] = 0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    X_float = bytes_to_float(X_bytes)
    Z = compute_features(X_float)
    n, k = Z.shape
    # standardize features
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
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
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights: magic, k, C, mu[k], sd[k], W[k*C], b[C]
    magic = 0x414E4F46  # "ANOF"
    out = struct.pack("<3i", magic, k, C)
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

static float byte_to_float(unsigned char b) {
    return (b / 255.0f) * 8.0f - 4.0f;
}

static int cmp_float(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 12 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights\n"); return 3; }
    int k = hd[1], C = hd[2];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    size_t expected = 12 + (size_t)k * 4 * 2 + (size_t)k * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *mu = (float *)(hd + 3);
    float *sd = mu + k;
    float *W = sd + k;
    float *b = W + (size_t)k * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * k);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }
        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = byte_to_float(xi[j]);
        // compute features
        float sum = 0, sum2 = 0;
        float minv = xf[0], maxv = xf[0];
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v * v;
            if (v < minv) minv = v; if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(fmaxf(0.0f, sum2 / 64.0f - mean * mean));
        feat[0] = mean; feat[1] = std; feat[2] = maxv - minv;
        // half window stats
        float sum_h1 = 0, sum2_h1 = 0, sum_h2 = 0, sum2_h2 = 0;
        for (int j = 0; j < 32; j++) { sum_h1 += xf[j]; sum2_h1 += xf[j] * xf[j]; }
        for (int j = 32; j < 64; j++) { sum_h2 += xf[j]; sum2_h2 += xf[j] * xf[j]; }
        float mean_h1 = sum_h1 / 32.0f, mean_h2 = sum_h2 / 32.0f;
        float std_h1 = sqrtf(fmaxf(0.0f, sum2_h1 / 32.0f - mean_h1 * mean_h1));
        float std_h2 = sqrtf(fmaxf(0.0f, sum2_h2 / 32.0f - mean_h2 * mean_h2));
        feat[3] = mean_h1 - mean_h2; feat[4] = std_h1 - std_h2;
        // first differences
        float diff[63];
        float max_abs_diff = 0, sum_abs_diff = 0;
        for (int j = 0; j < 63; j++) {
            diff[j] = xf[j+1] - xf[j];
            float ad = fabsf(diff[j]);
            if (ad > max_abs_diff) max_abs_diff = ad;
            sum_abs_diff += ad;
        }
        feat[5] = max_abs_diff; feat[6] = sum_abs_diff / 63.0f;
        // zero crossings of diff
        int zc = 0;
        float prev_sign = 0;
        for (int j = 0; j < 63; j++) {
            float s = (diff[j] > 0) - (diff[j] < 0);
            if (s != 0) {
                if (prev_sign != 0 && s != prev_sign) zc++;
                prev_sign = s;
            }
        }
        feat[7] = (float)zc;
        // second difference energy
        float diff2_energy = 0;
        for (int j = 0; j < 62; j++) {
            float d2 = diff[j+1] - diff[j];
            diff2_energy += d2 * d2;
        }
        feat[8] = diff2_energy;
        // robust spike count
        // median of xf
        float sorted[64];
        memcpy(sorted, xf, sizeof(xf));
        qsort(sorted, 64, sizeof(float), cmp_float);
        float median = (sorted[31] + sorted[32]) * 0.5f;
        // MAD
        float abs_dev[64];
        for (int j = 0; j < 64; j++) abs_dev[j] = fabsf(xf[j] - median);
        qsort(abs_dev, 64, sizeof(float), cmp_float);
        float mad = (abs_dev[31] + abs_dev[32]) * 0.5f;
        int spike_cnt = 0;
        if (mad > 0) {
            float threshold = 3.0f * mad;
            for (int j = 0; j < 64; j++) if (fabsf(xf[j] - median) > threshold) spike_cnt++;
        }
        feat[9] = (float)spike_cnt;
        // standardize
        for (int j = 0; j < k; j++) feat[j] = (feat[j] - mu[j]) / sd[j];
        // linear scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < k; j++) {
            float f = feat[j];
            for (int c = 0; c < C; c++) scores[c] += f * W[(size_t)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```