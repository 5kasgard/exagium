```hypothesis
Family: stat-linear (statistical features + linear classifier). The 64-byte windows are quantized sinusoids where anomalies (spike, level shift, frequency change) manifest in simple statistics: spikes → large max diff; level shifts → half-window mean difference; frequency changes → autocorrelation/zero-crossing changes. A linear model on 12 hand-crafted features (mean, std, min, max, max_diff, level_shift, zero_crossings, autocorr_1, high_freq_energy, skew, kurtosis, range) captures these with minimal compute. Fails if anomalies require joint temporal patterns not separable by marginal statistics.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 12

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):
    n, d = X.shape
    f = np.zeros((n, N_FEAT), dtype=np.float64)
    x = X.astype(np.float64)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: min
    f[:, 2] = x.min(axis=1)
    # 3: max
    f[:, 3] = x.max(axis=1)
    # 4: max absolute first difference (spike)
    diff = np.abs(x[:, 1:] - x[:, :-1])
    f[:, 4] = diff.max(axis=1)
    # 5: level shift (mean second half - mean first half)
    mid = d // 2
    f[:, 5] = x[:, mid:].mean(axis=1) - x[:, :mid].mean(axis=1)
    # 6: zero crossings of de-meaned signal
    x_dm = x - x.mean(axis=1, keepdims=True)
    signs = np.sign(x_dm)
    zero_cross = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1)
    f[:, 6] = zero_cross
    # 7: autocorrelation at lag 1
    x1 = x_dm[:, :-1]; x2 = x_dm[:, 1:]
    num = (x1 * x2).sum(axis=1)
    den = np.sqrt((x1**2).sum(axis=1) * (x2**2).sum(axis=1)) + 1e-8
    f[:, 7] = num / den
    # 8: high-frequency energy (Laplacian)
    if d >= 3:
        lap = x[:, 2:] - 2*x[:, 1:-1] + x[:, :-2]
        f[:, 8] = (lap**2).sum(axis=1)
    # 9: skew
    m3 = ((x_dm)**3).mean(axis=1)
    f[:, 9] = m3 / (f[:, 1]**3 + 1e-8)
    # 10: kurtosis (excess)
    m4 = ((x_dm)**4).mean(axis=1)
    f[:, 10] = m4 / (f[:, 1]**4 + 1e-8) - 3.0
    # 11: range
    f[:, 11] = f[:, 3] - f[:, 2]
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)
    # Extract features
    F = extract_features(X).astype(np.float32)
    # Z-score features
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (F - f_mean) / f_std
    n, k = Z.shape
    assert k == N_FEAT
    # Logistic regression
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
            exp_logits = np.exp(logits)
            P = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Pack weights: magic, n_feat, n_class, f_mean[12], f_std[12], W[12,2], b[2]
    magic = 0x53544C46  # "STLF"
    out = struct.pack("<3I", magic, N_FEAT, C)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x53544C46) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 12 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 12 + 4*12*2 + 4*12*2 + 4*2;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    const float *f_mean = (const float *)(hd + 3);
    const float *f_std = f_mean + 12;
    const float *W = f_std + 12;
    const float *b = W + 24;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int d = 64;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float feat[12];
        float sum = 0, sum2 = 0;
        for (int j = 0; j < d; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
        }
        float mean = sum / d;
        float std = sqrtf(sum2 / d - mean * mean);
        if (std < 1e-6f) std = 1e-6f;
        feat[0] = mean;
        feat[1] = std;
        float minv = 255, maxv = 0;
        float max_diff = 0;
        for (int j = 0; j < d; j++) {
            float v = xi[j];
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
            if (j > 0) {
                float diff = fabsf(v - xi[j-1]);
                if (diff > max_diff) max_diff = diff;
            }
        }
        feat[2] = minv;
        feat[3] = maxv;
        feat[4] = max_diff;
        float sum_first = 0, sum_second = 0;
        for (int j = 0; j < 32; j++) sum_first += xi[j];
        for (int j = 32; j < 64; j++) sum_second += xi[j];
        feat[5] = sum_second / 32.0f - sum_first / 32.0f;
        int zero_cross = 0;
        float prev_sign = 0;
        for (int j = 0; j < d; j++) {
            float dm = xi[j] - mean;
            float s = (dm > 0) - (dm < 0);
            if (j > 0 && s * prev_sign < 0) zero_cross++;
            prev_sign = s;
        }
        feat[6] = (float)zero_cross;
        float num = 0, den1 = 0, den2 = 0;
        for (int j = 0; j < d - 1; j++) {
            float x1 = xi[j] - mean;
            float x2 = xi[j+1] - mean;
            num += x1 * x2;
            den1 += x1 * x1;
            den2 += x2 * x2;
        }
        feat[7] = (den1 * den2 > 0) ? num / sqrtf(den1 * den2) : 0.0f;
        float hf_energy = 0;
        for (int j = 1; j < d - 1; j++) {
            float lap = xi[j+1] - 2*xi[j] + xi[j-1];
            hf_energy += lap * lap;
        }
        feat[8] = hf_energy;
        float m3 = 0, m4 = 0;
        for (int j = 0; j < d; j++) {
            float dm = xi[j] - mean;
            m3 += dm * dm * dm;
            m4 += dm * dm * dm * dm;
        }
        m3 /= d; m4 /= d;
        feat[9] = (std > 0) ? m3 / (std * std * std) : 0;
        feat[10] = (std > 0) ? m4 / (std * std * std * std) - 3.0f : 0;
        feat[11] = maxv - minv;
        float logits[2] = {b[0], b[1]};
        for (int f = 0; f < 12; f++) {
            float z = (feat[f] - f_mean[f]) / f_std[f];
            logits[0] += z * W[f * 2 + 0];
            logits[1] += z * W[f * 2 + 1];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```