```hypothesis
Family: label-stat — fixed statistical features + logistic regression.
Why: Anomalies are strong temporal deviations (spikes ±8σ, level shifts +6σ, freq changes) on 64-sample quantized sinusoids. A handful of robust statistics (mean, std, max|Δ|, max|Δ²|, half-window mean diff, zero-crossing rate, lag-1 autocorrelation, high-freq energy) capture these with near-perfect separation. Logistic regression on 8–10 features is far more expressive than per-byte linear, yet inference is a single 64-byte pass + tiny dot product (≈200 FLOPs/item), beating label-linear’s 64×256 table lookups.
Failure signal: Dev accuracy ≤ label-linear (≈0.95) or instructions/item ≥ label-linear.
```
```python
"""label-stat: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features per 64-byte window (all float32):
 0 mean, 1 std, 2 max, 3 min, 4 max|diff1|, 5 max|diff2|,
 6 mean_diff_halves, 7 zero_cross_rate, 8 acf1, 9 high_freq_energy
Exports: magic 0x53544154, n_feat, n_class, feat_mean[n_feat], feat_std[n_feat], W[n_feat][n_class], b[n_class]"""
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

def compute_features(X):  # X: (n, 64) uint8 -> (n, 10) float32
    n = X.shape[0]
    f = np.zeros((n, 10), dtype=np.float32)
    x = X.astype(np.float32)
    f[:, 0] = x.mean(axis=1)                       # mean
    f[:, 1] = x.std(axis=1)                        # std
    f[:, 2] = x.max(axis=1)                        # max
    f[:, 3] = x.min(axis=1)                        # min
    d1 = np.diff(x, axis=1)                        # (n, 63)
    f[:, 4] = np.abs(d1).max(axis=1)               # max|diff1|
    d2 = np.diff(d1, axis=1)                       # (n, 62)
    f[:, 5] = np.abs(d2).max(axis=1)               # max|diff2|
    f[:, 6] = x[:, 32:].mean(axis=1) - x[:, :32].mean(axis=1)  # half-window mean diff
    # zero-crossing rate relative to mean
    xc = x - f[:, 0:1]
    signs = np.sign(xc)
    signs[signs == 0] = 1
    zc = (signs[:, 1:] != signs[:, :-1]).sum(axis=1).astype(np.float32)
    f[:, 7] = zc / 63.0
    # lag-1 autocorrelation
    xm = x - f[:, 0:1]
    num = (xm[:, 1:] * xm[:, :-1]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-8
    f[:, 8] = num / den
    # high-frequency energy: sum of squared first differences
    f[:, 9] = (d1 * d1).sum(axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    F = compute_features(X)
    # standardize features
    f_mean = F.mean(axis=0).astype(np.float32)
    f_std = F.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)
    n, k = Z.shape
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
    # pack weights
    out = struct.pack("<4i", MAGIC, k, C, 0)  # last int unused (reserved)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-stat infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   int32 magic=0x53544154, n_feat, n_class, reserved
 *   float32 feat_mean[n_feat], feat_std[n_feat], W[n_feat][n_class], b[n_class] */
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
    if (nw < 16 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_class != 2 || n_feat != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2 * n_feat + n_feat * n_class + n_class);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + n_feat;
    const float *W         = feat_std + n_feat;
    const float *b         = W + (long)n_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[10], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // compute 10 features in one pass
        float sum = 0, sum2 = 0, maxv = -1e9, minv = 1e9;
        float max_d1 = 0, max_d2 = 0;
        float sum_half1 = 0, sum_half2 = 0;
        float zc = 0, acf_num = 0, acf_den = 0, hf_energy = 0;
        float prev = xi[0], prev2 = 0, prev_diff = 0;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
            if (j < 32) sum_half1 += v; else sum_half2 += v;
            if (j > 0) {
                float d1 = v - prev;
                float ad1 = d1 >= 0 ? d1 : -d1;
                if (ad1 > max_d1) max_d1 = ad1;
                hf_energy += d1 * d1;
                if (j > 1) {
                    float d2 = d1 - prev_diff;
                    float ad2 = d2 >= 0 ? d2 : -d2;
                    if (ad2 > max_d2) max_d2 = ad2;
                }
                prev_diff = d1;
                // zero crossing relative to running mean (approximate with final mean)
                // we'll compute zc after mean is known; defer
            }
            prev = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean * mean);
        if (std < 1e-6f) std = 1.0f;
        // second pass for zero-crossing and acf1 (or combine in one pass with delayed mean)
        // Simpler: recompute with known mean
        float xc_prev = xi[0] - mean;
        for (int j = 1; j < 64; j++) {
            float xc = xi[j] - mean;
            if ((xc >= 0) != (xc_prev >= 0)) zc += 1.0f;
            acf_num += xc * xc_prev;
            acf_den += xc * xc;
            xc_prev = xc;
        }
        acf_den += 1e-8f;
        f[0] = mean; f[1] = std; f[2] = maxv; f[3] = minv;
        f[4] = max_d1; f[5] = max_d2;
        f[6] = (sum_half2 - sum_half1) / 32.0f;
        f[7] = zc / 63.0f;
        f[8] = acf_num / acf_den;
        f[9] = hf_energy;
        // standardize and score
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < n_feat; j++) {
            float z = (f[j] - feat_mean[j]) / feat_std[j];
            scores[0] += z * W[j * 2 + 0];
            scores[1] += z * W[j * 2 + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```