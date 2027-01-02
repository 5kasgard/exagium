```hypothesis
Family: featlin (linear classifier on handcrafted time-series features). The anomaly types (spike, level shift, frequency change) are well captured by statistical features (mean, variance, differences, autocorrelation, DFT magnitudes). A linear model on 16 such features should achieve high accuracy with very low inference cost (microseconds per item). If dev accuracy is below 0.98 or instructions per item exceed 5000, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
FEAT_DIM = 16
MAGIC = 0x46454154  # 'FEAT'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (N, 64) uint8
    N = X.shape[0]
    f = np.zeros((N, FEAT_DIM), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean
    f[:,0] = x.mean(axis=1)
    # 1: std
    f[:,1] = x.std(axis=1)
    # 2: min
    f[:,2] = x.min(axis=1)
    # 3: max
    f[:,3] = x.max(axis=1)
    # 4: range
    f[:,4] = f[:,3] - f[:,2]
    # first differences
    diff1 = x[:,1:] - x[:,:-1]  # (N,63)
    # 5: mean abs diff1
    f[:,5] = np.abs(diff1).mean(axis=1)
    # 6: max abs diff1
    f[:,6] = np.abs(diff1).max(axis=1)
    # second differences
    diff2 = diff1[:,1:] - diff1[:,:-1]  # (N,62)
    # 7: mean abs diff2
    f[:,7] = np.abs(diff2).mean(axis=1)
    # 8: max abs diff2
    f[:,8] = np.abs(diff2).max(axis=1)
    # autocorrelation lag 1 and 2
    xc = x - x.mean(axis=1, keepdims=True)
    var = (xc**2).sum(axis=1) + 1e-8
    # 9: acf1
    f[:,9] = (xc[:,:-1] * xc[:,1:]).sum(axis=1) / var
    # 10: acf2
    f[:,10] = (xc[:,:-2] * xc[:,2:]).sum(axis=1) / var
    # DFT magnitudes for bins 1..4 (real DFT, 64 points)
    # We'll compute using precomputed cos/sin for each bin
    n = 64
    bins = 4
    for k in range(1, bins+1):
        angles = 2 * np.pi * k * np.arange(n) / n
        cos_t = np.cos(angles).astype(np.float32)
        sin_t = np.sin(angles).astype(np.float32)
        real = (x * cos_t).sum(axis=1)
        imag = (x * sin_t).sum(axis=1)
        mag = np.sqrt(real*real + imag*imag)
        f[:, 10+k] = mag
    # 15: high-frequency energy ratio (bins 5-10 / total)
    # compute total energy (sum of squares of all bins, but we can approximate)
    # We'll compute DFT for bins 5-10
    hf_energy = np.zeros(N, dtype=np.float32)
    total_energy = np.zeros(N, dtype=np.float32)
    for k in range(1, 11):
        angles = 2 * np.pi * k * np.arange(n) / n
        cos_t = np.cos(angles).astype(np.float32)
        sin_t = np.sin(angles).astype(np.float32)
        real = (x * cos_t).sum(axis=1)
        imag = (x * sin_t).sum(axis=1)
        mag2 = real*real + imag*imag
        total_energy += mag2
        if k >= 5:
            hf_energy += mag2
    f[:,15] = hf_energy / (total_energy + 1e-8)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    # Extract features
    F = extract_features(X)  # (N, FEAT_DIM)
    # Standardize features on training set
    mean = F.mean(axis=0).astype(np.float32)
    std = F.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    F = (F - mean) / std
    n, d = F.shape
    assert d == FEAT_DIM
    # Logistic regression (softmax) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = F[idx], y[idx]
            # forward
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient
            grad_logits = probs
            grad_logits[np.arange(len(yy)), yy] -= 1.0
            grad_logits /= len(yy)
            grad_W = z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grads = [grad_W.astype(np.float32), grad_b.astype(np.float32)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Pack weights
    out = struct.pack("<3i", MAGIC, FEAT_DIM, C)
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

#define FEAT_DIM 16
#define N_SAMPLES 64

// Precompute cos/sin for DFT bins 1..10
static float cos_table[10][N_SAMPLES];
static float sin_table[10][N_SAMPLES];

static void init_dft_tables() {
    for (int k = 1; k <= 10; k++) {
        for (int n = 0; n < N_SAMPLES; n++) {
            float angle = 2.0f * M_PI * k * n / N_SAMPLES;
            cos_table[k-1][n] = cosf(angle);
            sin_table[k-1][n] = sinf(angle);
        }
    }
}

static void compute_features(const unsigned char *x, float *feat, const float *mean, const float *std) {
    // Convert to float
    float xf[N_SAMPLES];
    for (int i = 0; i < N_SAMPLES; i++) xf[i] = (float)x[i];

    // 0: mean
    float sum = 0.0f;
    for (int i = 0; i < N_SAMPLES; i++) sum += xf[i];
    float mean_x = sum / N_SAMPLES;
    feat[0] = mean_x;

    // 1: std, 2: min, 3: max
    float min_x = xf[0], max_x = xf[0], var = 0.0f;
    for (int i = 0; i < N_SAMPLES; i++) {
        float v = xf[i];
        if (v < min_x) min_x = v;
        if (v > max_x) max_x = v;
        float d = v - mean_x;
        var += d * d;
    }
    feat[1] = sqrtf(var / N_SAMPLES);
    feat[2] = min_x;
    feat[3] = max_x;
    feat[4] = max_x - min_x;

    // First differences
    float diff1[N_SAMPLES-1];
    float sum_abs_diff1 = 0.0f, max_abs_diff1 = 0.0f;
    for (int i = 0; i < N_SAMPLES-1; i++) {
        float d = xf[i+1] - xf[i];
        diff1[i] = d;
        float ad = fabsf(d);
        sum_abs_diff1 += ad;
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
    }
    feat[5] = sum_abs_diff1 / (N_SAMPLES-1);
    feat[6] = max_abs_diff1;

    // Second differences
    float diff2[N_SAMPLES-2];
    float sum_abs_diff2 = 0.0f, max_abs_diff2 = 0.0f;
    for (int i = 0; i < N_SAMPLES-2; i++) {
        float d = diff1[i+1] - diff1[i];
        diff2[i] = d;
        float ad = fabsf(d);
        sum_abs_diff2 += ad;
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
    }
    feat[7] = sum_abs_diff2 / (N_SAMPLES-2);
    feat[8] = max_abs_diff2;

    // Autocorrelation lag 1 and 2
    // xc = x - mean_x
    float xc[N_SAMPLES];
    for (int i = 0; i < N_SAMPLES; i++) xc[i] = xf[i] - mean_x;
    float var_sum = 0.0f;
    for (int i = 0; i < N_SAMPLES; i++) var_sum += xc[i] * xc[i];
    var_sum += 1e-8f;

    float acf1 = 0.0f, acf2 = 0.0f;
    for (int i = 0; i < N_SAMPLES-1; i++) acf1 += xc[i] * xc[i+1];
    for (int i = 0; i < N_SAMPLES-2; i++) acf2 += xc[i] * xc[i+2];
    feat[9] = acf1 / var_sum;
    feat[10] = acf2 / var_sum;

    // DFT magnitudes bins 1..4 -> feat[11]..feat[14]
    for (int k = 1; k <= 4; k++) {
        float real = 0.0f, imag = 0.0f;
        for (int n = 0; n < N_SAMPLES; n++) {
            real += xf[n] * cos_table[k-1][n];
            imag += xf[n] * sin_table[k-1][n];
        }
        feat[10 + k] = sqrtf(real*real + imag*imag);
    }

    // High-frequency energy ratio (bins 5-10 / total bins 1-10) -> feat[15]
    float hf_energy = 0.0f, total_energy = 0.0f;
    for (int k = 1; k <= 10; k++) {
        float real = 0.0f, imag = 0.0f;
        for (int n = 0; n < N_SAMPLES; n++) {
            real += xf[n] * cos_table[k-1][n];
            imag += xf[n] * sin_table[k-1][n];
        }
        float mag2 = real*real + imag*imag;
        total_energy += mag2;
        if (k >= 5) hf_energy += mag2;
    }
    feat[15] = hf_energy / (total_energy + 1e-8f);

    // Normalize
    for (int i = 0; i < FEAT_DIM; i++) {
        feat[i] = (feat[i] - mean[i]) / std[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != FEAT_DIM || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L*F*2 + 4L*F*C + 4L*C; // magic(3*4) + mean(F) + std(F) + W(F*C) + b(C)
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std = mean + F;
    const float *W = std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[FEAT_DIM];
    float scores[2];

    init_dft_tables();

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != N_SAMPLES) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, N_SAMPLES); return 3; }
        compute_features(xi, feat, mean, std);
        // scores = feat @ W + b
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < F; f++) s += feat[f] * W[(long)f * C + c];
            scores[c] = s;
        }
        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```