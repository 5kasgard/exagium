```hypothesis
Family: statfeat (statistical feature extraction + logistic regression).
Why: The anomaly types (spike, level shift, frequency change) produce clear statistical signatures in mean, variance, max difference, half-window mean shift, high-frequency energy ratio, range, and skewness. A linear model on these 7 handcrafted features is extremely cheap (≈2000 ops/item) and captures the relevant signal structure better than a per-byte linear model.
Failure: If dev accuracy is below label-linear (≈0.9695) or instructions per item exceed 10k, the feature set is insufficient or too costly.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def compute_features(X):  # X is (n, 64) uint8
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((n, 7), dtype=np.float32)
    # mean
    feats[:,0] = Xf.mean(axis=1)
    # std
    feats[:,1] = Xf.std(axis=1)
    # max diff
    diff = np.abs(Xf[:,1:] - Xf[:,:-1])
    feats[:,2] = diff.max(axis=1)
    # level shift
    feats[:,3] = Xf[:,:32].mean(axis=1) - Xf[:,32:].mean(axis=1)
    # hf energy ratio
    diff_sq = diff**2
    var = np.sum((Xf - feats[:,0:1])**2, axis=1)
    hf = np.sum(diff_sq, axis=1)
    feats[:,4] = np.where(var > 0, hf / var, 0.0)
    # range
    feats[:,5] = Xf.max(axis=1) - Xf.min(axis=1)
    # skewness
    centered = Xf - feats[:,0:1]
    skew_num = np.sum(centered**3, axis=1)
    std3 = feats[:,1]**3
    feats[:,6] = np.where(std3 > 0, skew_num / (n * std3), 0.0)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)
    
    feats = compute_features(X)
    # normalize
    fmean = feats.mean(axis=0)
    fstd = feats.std(axis=0)
    fstd[fstd == 0] = 1.0
    Z = (feats - fmean) / fstd
    n, d = Z.shape
    
    # binary logistic regression
    W = (rng.uniform(-1, 1, d) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.float32(0.0)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            p = 1.0 / (1.0 + np.exp(-scores))
            grad = p - yy
            grad_W = z.T @ grad / len(yy) + L2 * W
            grad_b = grad.mean()
            t += 1
            for i, (p_arr, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p_arr -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    
    # write weights.bin
    # magic: 0x53544154 ("STAT")
    # int32: n_features (7)
    # for each feature: float32 mean, float32 std
    # float32 weights[d], float32 bias
    out = struct.pack("<Ii", 0x53544154, d)
    out += np.stack([fmean, fstd], axis=1).astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += struct.pack("<f", b)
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    int32_t d = *(int32_t*)(wb + 4);
    if (magic != 0x53544154 || d != 7) { fprintf(stderr, "bad weights magic or feature count\n"); return 3; }
    int expected = 8 + d * 2 * 4 + d * 4 + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *fmean = (float*)(wb + 8);
    float *fstd = fmean + d;
    float *W = fstd + d;
    float b = *(float*)(W + d);
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // compute features
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xi[j];
        float mean = sum / 64.0f;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xi[j] - mean; var += d*d; }
        var /= 64.0f;
        float std = sqrtf(var);
        float max_diff = 0.0f;
        for (int j = 1; j < 64; j++) {
            float diff = fabsf(xi[j] - xi[j-1]);
            if (diff > max_diff) max_diff = diff;
        }
        float sum_first = 0.0f, sum_last = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += xi[j];
        for (int j = 32; j < 64; j++) sum_last += xi[j];
        float level_shift = sum_first/32.0f - sum_last/32.0f;
        float hf = 0.0f;
        for (int j = 1; j < 64; j++) { float diff = xi[j] - xi[j-1]; hf += diff*diff; }
        float hf_ratio = (var > 0.0f) ? hf / (64.0f * var) : 0.0f;
        float min = xi[0], max = xi[0];
        for (int j = 1; j < 64; j++) {
            if (xi[j] < min) min = xi[j];
            if (xi[j] > max) max = xi[j];
        }
        float range = max - min;
        float skew_num = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xi[j] - mean; skew_num += d*d*d; }
        float skew = (std > 0.0f) ? skew_num / (64.0f * std*std*std) : 0.0f;
        
        float feats[7] = {mean, std, max_diff, level_shift, hf_ratio, range, skew};
        float score = b;
        for (int j = 0; j < 7; j++) {
            float norm = (fstd[j] > 0.0f) ? (feats[j] - fmean[j]) / fstd[j] : 0.0f;
            score += norm * W[j];
        }
        best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```