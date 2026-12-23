```hypothesis
Family: label-anomfeat (feature-based linear model on temporal statistics).
Why: Anomalies (spikes ±8σ, level shifts +6σ, frequency changes) alter mean, variance, autocorrelation, and difference distributions of the 64-sample window. A linear model on 12 handcrafted features (mean, std, 1st/2nd difference stats, autocorrelations, zero-crossings, high-frequency energy) captures these signatures better than raw per-byte linear, with similar inference cost (12 features vs 64 bytes).
Failure: If dev accuracy does not exceed label-linear, the raw bytes already suffice or the features are insufficient.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 12
MAGIC = 0x46454154  # "FEAT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float64)
    x = X.astype(np.float64)
    for i in range(n):
        xi = x[i]
        # 0: mean
        mean = xi.mean()
        f[i,0] = mean
        # 1: std
        std = xi.std()
        f[i,1] = std if std > 0 else 1.0
        # first differences
        diff = xi[1:] - xi[:-1]  # 63
        mean_diff = diff.mean()
        std_diff = diff.std()
        f[i,2] = mean_diff
        f[i,3] = std_diff if std_diff > 0 else 1.0
        f[i,4] = diff.max()
        f[i,5] = diff.min()
        # second differences
        diff2 = diff[1:] - diff[:-1]  # 62
        mean_diff2 = diff2.mean()
        std_diff2 = diff2.std()
        f[i,6] = mean_diff2
        f[i,7] = std_diff2 if std_diff2 > 0 else 1.0
        # autocorrelation lag 1
        xc = xi - mean
        denom = (xc * xc).sum()
        if denom > 0:
            f[i,8] = (xc[:-1] * xc[1:]).sum() / denom
            f[i,9] = (xc[:-2] * xc[2:]).sum() / denom
        else:
            f[i,8] = 0.0
            f[i,9] = 0.0
        # zero crossings of diff
        f[i,10] = np.sum((diff[:-1] * diff[1:]) < 0)
        # high frequency energy (mean squared second diff)
        f[i,11] = (diff2 * diff2).mean()
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    # compute features
    Z = compute_features(X).astype(np.float32)
    # normalize features
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std
    n, k = Z.shape
    # linear model (H=0)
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
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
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
    out = struct.pack("<4i", MAGIC, N_FEAT, C, 0)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 12 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (2 * n_feat + n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + n_feat;
    const float *W         = feat_std  + n_feat;
    const float *b         = W         + (long)n_feat * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // compute features
        double sum = 0.0;
        for (int j = 0; j < 64; j++) sum += xi[j];
        double mean = sum / 64.0;
        feat[0] = (float)mean;
        double var = 0.0;
        for (int j = 0; j < 64; j++) { double d = xi[j] - mean; var += d * d; }
        double std = sqrt(var / 64.0);
        feat[1] = (float)(std > 0 ? std : 1.0);
        // first differences
        double diff[63];
        for (int j = 0; j < 63; j++) diff[j] = (double)xi[j+1] - xi[j];
        double sum_diff = 0.0, sum_diff2 = 0.0;
        double max_diff = diff[0], min_diff = diff[0];
        for (int j = 0; j < 63; j++) {
            sum_diff += diff[j];
            double d = diff[j] - sum_diff/63.0; // will correct later
            if (diff[j] > max_diff) max_diff = diff[j];
            if (diff[j] < min_diff) min_diff = diff[j];
        }
        double mean_diff = sum_diff / 63.0;
        for (int j = 0; j < 63; j++) { double d = diff[j] - mean_diff; sum_diff2 += d * d; }
        double std_diff = sqrt(sum_diff2 / 63.0);
        feat[2] = (float)mean_diff;
        feat[3] = (float)(std_diff > 0 ? std_diff : 1.0);
        feat[4] = (float)max_diff;
        feat[5] = (float)min_diff;
        // second differences
        double diff2[62];
        for (int j = 0; j < 62; j++) diff2[j] = diff[j+1] - diff[j];
        double sum_diff2_ = 0.0, sum_diff2_2 = 0.0;
        for (int j = 0; j < 62; j++) sum_diff2_ += diff2[j];
        double mean_diff2 = sum_diff2_ / 62.0;
        for (int j = 0; j < 62; j++) { double d = diff2[j] - mean_diff2; sum_diff2_2 += d * d; }
        double std_diff2 = sqrt(sum_diff2_2 / 62.0);
        feat[6] = (float)mean_diff2;
        feat[7] = (float)(std_diff2 > 0 ? std_diff2 : 1.0);
        // autocorrelation lag 1 and 2
        double xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xi[j] - mean;
        double denom = 0.0;
        for (int j = 0; j < 64; j++) denom += xc[j] * xc[j];
        if (denom > 0) {
            double num1 = 0.0, num2 = 0.0;
            for (int j = 0; j < 63; j++) num1 += xc[j] * xc[j+1];
            for (int j = 0; j < 62; j++) num2 += xc[j] * xc[j+2];
            feat[8] = (float)(num1 / denom);
            feat[9] = (float)(num2 / denom);
        } else {
            feat[8] = 0.0f; feat[9] = 0.0f;
        }
        // zero crossings of diff
        int zc = 0;
        for (int j = 0; j < 62; j++) if (diff[j] * diff[j+1] < 0) zc++;
        feat[10] = (float)zc;
        // high frequency energy
        double hfe = 0.0;
        for (int j = 0; j < 62; j++) hfe += diff2[j] * diff2[j];
        feat[11] = (float)(hfe / 62.0);
        // normalize
        for (int f = 0; f < 12; f++) feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        // linear scores
        for (int c = 0; c < 2; c++) {
            double s = b[c];
            for (int f = 0; f < 12; f++) s += feat[f] * W[(long)f * 2 + c];
            score[c] = (float)s;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```