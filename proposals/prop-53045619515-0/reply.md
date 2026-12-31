```hypothesis
Family: anostat (anomaly statistics). Hand-crafted time-series features (mean/shift, spike, frequency) capture the three anomaly types directly. Logistic regression on ~20 features should match or beat 0.988 accuracy at ~1/30 the CPU cost of the best CNN. Failure: if feature set misses subtle anomaly signatures or quantization destroys signal, accuracy drops below 0.97.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F53  # "ANOS"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 20), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: min
    f[:, 2] = x.min(axis=1)
    # 3: max
    f[:, 3] = x.max(axis=1)
    # 4: range
    f[:, 4] = f[:, 3] - f[:, 2]
    # 5: mean first half
    f[:, 5] = x[:, :32].mean(axis=1)
    # 6: mean second half
    f[:, 6] = x[:, 32:].mean(axis=1)
    # 7: mean diff (level shift)
    f[:, 7] = f[:, 6] - f[:, 5]
    # 8: std first half
    f[:, 8] = x[:, :32].std(axis=1)
    # 9: std second half
    f[:, 9] = x[:, 32:].std(axis=1)
    # 10: max consecutive diff (spike)
    diff = np.abs(x[:, 1:] - x[:, :-1])
    f[:, 10] = diff.max(axis=1)
    # 11: max diff from local median (window 3)
    med3 = np.median(np.stack([x[:, :-2], x[:, 1:-1], x[:, 2:]], axis=2), axis=2)
    diff_med = np.abs(x[:, 1:-1] - med3)
    f[:, 11] = diff_med.max(axis=1)
    # 12: zero crossing rate (center 128)
    zc = ((x[:, :-1] - 128) * (x[:, 1:] - 128) < 0).sum(axis=1)
    f[:, 12] = zc / 63.0
    # 13: zcr first half
    zc1 = ((x[:, :31] - 128) * (x[:, 1:32] - 128) < 0).sum(axis=1)
    f[:, 13] = zc1 / 31.0
    # 14: zcr second half
    zc2 = ((x[:, 32:63] - 128) * (x[:, 33:] - 128) < 0).sum(axis=1)
    f[:, 14] = zc2 / 31.0
    # 15: zcr diff (freq change)
    f[:, 15] = f[:, 14] - f[:, 13]
    # 16: autocorr lag1 first half
    x1 = x[:, :31] - x[:, :31].mean(axis=1, keepdims=True)
    x2 = x[:, 1:32] - x[:, 1:32].mean(axis=1, keepdims=True)
    num = (x1 * x2).sum(axis=1)
    den = (x1 * x1).sum(axis=1) + 1e-6
    f[:, 16] = num / den
    # 17: autocorr lag1 second half
    x1 = x[:, 32:63] - x[:, 32:63].mean(axis=1, keepdims=True)
    x2 = x[:, 33:] - x[:, 33:].mean(axis=1, keepdims=True)
    num = (x1 * x2).sum(axis=1)
    den = (x1 * x1).sum(axis=1) + 1e-6
    f[:, 17] = num / den
    # 18: autocorr diff
    f[:, 18] = f[:, 17] - f[:, 16]
    # 19: AC energy (sum of squares around 128)
    f[:, 19] = ((x - 128) ** 2).sum(axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = extract_features(X)
    # Standardize on training set
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    # Linear only (H=0)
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
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Pack weights: magic, n_features, H=0, C, f_mean[k], f_std[k], W[k*C], b[C]
    out = struct.pack("<4i", MAGIC, k, 0, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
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

static void extract_features(const unsigned char *x, float *feat) {
    float sum = 0, sum2 = 0, minv = 255, maxv = 0;
    for (int i = 0; i < 64; i++) {
        float v = x[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float std = sqrtf(sum2 / 64.0f - mean * mean);
    feat[0] = mean;
    feat[1] = std;
    feat[2] = minv;
    feat[3] = maxv;
    feat[4] = maxv - minv;
    // halves
    float sum1 = 0, sum2h = 0, sum2_1 = 0, sum2_2 = 0;
    for (int i = 0; i < 32; i++) { sum1 += x[i]; sum2_1 += x[i] * x[i]; }
    for (int i = 32; i < 64; i++) { sum2h += x[i]; sum2_2 += x[i] * x[i]; }
    float mean1 = sum1 / 32.0f;
    float mean2 = sum2h / 32.0f;
    feat[5] = mean1;
    feat[6] = mean2;
    feat[7] = mean2 - mean1;
    feat[8] = sqrtf(sum2_1 / 32.0f - mean1 * mean1);
    feat[9] = sqrtf(sum2_2 / 32.0f - mean2 * mean2);
    // max consecutive diff
    float max_diff = 0;
    for (int i = 0; i < 63; i++) {
        float d = fabsf(x[i+1] - x[i]);
        if (d > max_diff) max_diff = d;
    }
    feat[10] = max_diff;
    // max diff from local median (window 3)
    float max_diff_med = 0;
    for (int i = 1; i < 63; i++) {
        float a = x[i-1], b = x[i], c = x[i+1];
        float med = a + b + c - fminf(fminf(a,b), fmaxf(a,b)) - fmaxf(fminf(a,b), fmaxf(a,b)); // median of 3
        float d = fabsf(b - med);
        if (d > max_diff_med) max_diff_med = d;
    }
    feat[11] = max_diff_med;
    // zero crossing rate (center 128)
    int zc = 0, zc1 = 0, zc2 = 0;
    for (int i = 0; i < 63; i++) {
        if ((x[i] - 128) * (x[i+1] - 128) < 0) {
            zc++;
            if (i < 31) zc1++;
            else if (i >= 32 && i < 63) zc2++;
        }
    }
    feat[12] = zc / 63.0f;
    feat[13] = zc1 / 31.0f;
    feat[14] = zc2 / 31.0f;
    feat[15] = feat[14] - feat[13];
    // autocorr lag1 first half
    float mu1 = mean1, mu2 = mean2;
    float num1 = 0, den1 = 0, num2 = 0, den2 = 0;
    for (int i = 0; i < 31; i++) {
        float d1 = x[i] - mu1;
        float d2 = x[i+1] - mu1;
        num1 += d1 * d2;
        den1 += d1 * d1;
    }
    feat[16] = (den1 > 1e-6f) ? num1 / den1 : 0.0f;
    for (int i = 32; i < 63; i++) {
        float d1 = x[i] - mu2;
        float d2 = x[i+1] - mu2;
        num2 += d1 * d2;
        den2 += d1 * d1;
    }
    feat[17] = (den2 > 1e-6f) ? num2 / den2 : 0.0f;
    feat[18] = feat[17] - feat[16];
    // AC energy around 128
    float energy = 0;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - 128.0f;
        energy += d * d;
    }
    feat[19] = energy;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x414E4F53) { fprintf(stderr, "bad weights\n"); return 3; }
    int K = hd[1], H = hd[2], C = hd[3];
    if (K != 20 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (K + K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *f_mean = (const float *)(hd + 4);
    const float *f_std = f_mean + K;
    const float *W = f_std + K;
    const float *b = W + K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20], z[20], score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat);
        for (int j = 0; j < K; j++) z[j] = (feat[j] - f_mean[j]) / f_std[j];
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < K; j++) s += z[j] * W[j * C + c];
            score[c] = s;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```