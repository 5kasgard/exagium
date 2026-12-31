```hypothesis
Family: anomfeat2 — 12 handcrafted time-series features (mean, std, range, max abs deviation from median, half-window mean diff, half-window var ratio, lag-1 autocorrelation, spike count, total variation, spectral flatness via FFT magnitude ratio, zero-crossing rate, energy in high-frequency DFT bins) fed to a logistic regression. This directly targets the three anomaly types (spike, level shift, frequency change) with minimal computation. Expect >0.98 dev accuracy at <10k instructions/item. If dev accuracy ≤0.97, the feature set is insufficient.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 12  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feat = np.zeros((n, F), dtype=np.float32)
    x = X.astype(np.float32) / 255.0 * 8.0 - 4.0  # approximate original signal
    for i in range(n):
        xi = x[i]
        # 0: mean
        feat[i, 0] = xi.mean()
        # 1: std
        feat[i, 1] = xi.std()
        # 2: range
        feat[i, 2] = xi.max() - xi.min()
        # 3: max absolute deviation from median
        med = np.median(xi)
        feat[i, 3] = np.max(np.abs(xi - med))
        # 4: half-window mean diff (first 32 vs last 32)
        feat[i, 4] = xi[:32].mean() - xi[32:].mean()
        # 5: half-window variance ratio (first/last, avoid div0)
        v1 = xi[:32].var()
        v2 = xi[32:].var()
        feat[i, 5] = v1 / (v2 + 1e-6)
        # 6: lag-1 autocorrelation
        if np.std(xi) > 1e-6:
            feat[i, 6] = np.corrcoef(xi[:-1], xi[1:])[0,1]
        else:
            feat[i, 6] = 0.0
        # 7: spike count (|value - median| > 3*std)
        std = xi.std()
        if std > 1e-6:
            feat[i, 7] = np.sum(np.abs(xi - med) > 3.0 * std)
        else:
            feat[i, 7] = 0.0
        # 8: total variation
        feat[i, 8] = np.sum(np.abs(np.diff(xi)))
        # 9: spectral flatness (ratio of geometric mean to arithmetic mean of FFT magnitude)
        fft = np.fft.rfft(xi)
        mag = np.abs(fft) + 1e-12
        geom = np.exp(np.mean(np.log(mag)))
        arith = np.mean(mag)
        feat[i, 9] = geom / arith
        # 10: zero-crossing rate (relative to mean)
        zero_cross = np.sum((xi[:-1] - feat[i,0]) * (xi[1:] - feat[i,0]) < 0)
        feat[i, 10] = zero_cross / 63.0
        # 11: high-frequency energy ratio (sum of squared magnitudes of top 1/4 DFT bins / total)
        total_energy = np.sum(mag**2)
        if total_energy > 0:
            hf = mag[len(mag)//4:]  # highest quarter
            feat[i, 11] = np.sum(hf**2) / total_energy
        else:
            feat[i, 11] = 0.0
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # compute features
    Z = compute_features(X)  # (n, F)
    n, f = Z.shape
    # standardize features
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    # logistic regression weights
    W = (rng.uniform(-1, 1, (f, C)) * math.sqrt(6.0 / f)).astype(np.float32)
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
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, F, C, mean[F], std[F], W[F*C], b[C]
    magic = 0x414E4F46  # "ANOF"
    out = struct.pack("<3i", magic, f, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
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

// compute 12 features from 64 uint8 samples (same as train.py)
static void compute_features(const unsigned char *xi, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = xi[i] / 255.0f * 8.0f - 4.0f;

    // 0: mean
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    feat[0] = sum / 64.0f;

    // 1: std
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - feat[0]; var += d*d; }
    feat[1] = sqrtf(var / 64.0f);

    // 2: range
    float mn = x[0], mx = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    feat[2] = mx - mn;

    // 3: max abs deviation from median
    // median via sorting copy
    float sorted[64];
    memcpy(sorted, x, 64*sizeof(float));
    for (int i = 0; i < 63; i++)
        for (int j = i+1; j < 64; j++)
            if (sorted[j] < sorted[i]) { float t=sorted[i]; sorted[i]=sorted[j]; sorted[j]=t; }
    float med = (sorted[31] + sorted[32]) * 0.5f;
    float max_dev = 0.0f;
    for (int i = 0; i < 64; i++) { float d = fabsf(x[i] - med); if (d > max_dev) max_dev = d; }
    feat[3] = max_dev;

    // 4: half-window mean diff
    float sum1 = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 32; i++) sum1 += x[i];
    for (int i = 32; i < 64; i++) sum2 += x[i];
    feat[4] = sum1/32.0f - sum2/32.0f;

    // 5: half-window variance ratio
    float v1 = 0.0f, v2 = 0.0f;
    float m1 = sum1/32.0f, m2 = sum2/32.0f;
    for (int i = 0; i < 32; i++) { float d = x[i] - m1; v1 += d*d; }
    for (int i = 32; i < 64; i++) { float d = x[i] - m2; v2 += d*d; }
    v1 /= 32.0f; v2 /= 32.0f;
    feat[5] = v1 / (v2 + 1e-6f);

    // 6: lag-1 autocorrelation
    float std_all = feat[1];
    if (std_all > 1e-6f) {
        float cov = 0.0f;
        for (int i = 0; i < 63; i++) cov += (x[i] - feat[0]) * (x[i+1] - feat[0]);
        cov /= 63.0f;
        feat[6] = cov / (std_all * std_all);
    } else {
        feat[6] = 0.0f;
    }

    // 7: spike count (|x - med| > 3*std)
    int spikes = 0;
    if (std_all > 1e-6f) {
        for (int i = 0; i < 64; i++) if (fabsf(x[i] - med) > 3.0f * std_all) spikes++;
    }
    feat[7] = (float)spikes;

    // 8: total variation
    float tv = 0.0f;
    for (int i = 0; i < 63; i++) tv += fabsf(x[i+1] - x[i]);
    feat[8] = tv;

    // 9: spectral flatness (geometric mean / arithmetic mean of FFT magnitude)
    // simple DFT for 64 real -> 33 complex bins (0..32)
    float re[33], im[33];
    for (int k = 0; k < 33; k++) {
        float sr = 0.0f, si = 0.0f;
        for (int n = 0; n < 64; n++) {
            float ang = -2.0f * M_PI * k * n / 64.0f;
            sr += x[n] * cosf(ang);
            si += x[n] * sinf(ang);
        }
        re[k] = sr; im[k] = si;
    }
    float mag[33];
    for (int k = 0; k < 33; k++) mag[k] = sqrtf(re[k]*re[k] + im[k]*im[k]) + 1e-12f;
    float log_sum = 0.0f, arith_sum = 0.0f;
    for (int k = 0; k < 33; k++) { log_sum += logf(mag[k]); arith_sum += mag[k]; }
    float geom = expf(log_sum / 33.0f);
    float arith = arith_sum / 33.0f;
    feat[9] = geom / arith;

    // 10: zero-crossing rate (relative to mean)
    int zc = 0;
    for (int i = 0; i < 63; i++) {
        float d1 = x[i] - feat[0];
        float d2 = x[i+1] - feat[0];
        if (d1 * d2 < 0.0f) zc++;
    }
    feat[10] = zc / 63.0f;

    // 11: high-frequency energy ratio (top quarter of DFT bins)
    float total_energy = 0.0f;
    for (int k = 0; k < 33; k++) total_energy += mag[k]*mag[k];
    float hf_energy = 0.0f;
    if (total_energy > 0.0f) {
        for (int k = 33*3/4; k < 33; k++) hf_energy += mag[k]*mag[k];
        feat[11] = hf_energy / total_energy;
    } else {
        feat[11] = 0.0f;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 12 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // layout: magic(4), F(4), C(4), mean[F*4], std[F*4], W[F*C*4], b[C*4]
    long expected = 12 + (long)F*4*2 + (long)F*C*4 + (long)C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 3);
    const float *std = mean + F;
    const float *W = std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], z[12], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < F; j++) z[j] = (feat[j] - mean[j]) / std[j];
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) sum += z[j] * W[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```