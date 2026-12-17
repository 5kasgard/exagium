```hypothesis
Family: label-anom (handcrafted features + linear). Anomalies (spike, level shift, frequency change) produce distinct signatures in difference and spectral features. A linear model on 20 handcrafted features (global stats, 1st/2nd difference stats, 8 window variances, 3 autocorrelations) captures these better than raw bytes. Expect >92% dev accuracy (label-linear ~88%). Failure: accuracy ≤ label-linear or CPU cost >2× label-linear.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 20), dtype=np.float32)
    x = X.astype(np.float32)  # 0..255
    for i in range(n):
        xi = x[i]
        # 0: mean
        f[i,0] = xi.mean()
        # 1: std
        f[i,1] = xi.std()
        # 2: range
        f[i,2] = xi.max() - xi.min()
        # first differences
        d1 = xi[1:] - xi[:-1]  # 63
        f[i,3] = d1.mean()
        f[i,4] = d1.std()
        f[i,5] = np.abs(d1).max()
        # second differences
        d2 = d1[1:] - d1[:-1]  # 62
        f[i,6] = d2.mean()
        f[i,7] = d2.std()
        f[i,8] = np.abs(d2).max()
        # 8 window variances (8 samples each)
        for w in range(8):
            seg = xi[w*8:(w+1)*8]
            f[i,9+w] = seg.var()
        # autocorrelations at lags 1,2,4
        mu = xi.mean()
        var = ((xi - mu)**2).sum()
        if var > 0:
            for lag_idx, lag in enumerate([1,2,4]):
                corr = ((xi[:-lag] - mu) * (xi[lag:] - mu)).sum() / var
                f[i,17+lag_idx] = corr
        else:
            f[i,17:20] = 0.0
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = 20

    # compute features
    Z = compute_features(X_raw)  # (n, F) float32
    n = Z.shape[0]

    # normalize features using training statistics
    mean = Z.mean(axis=0).astype(np.float32)
    std = Z.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    rng = np.random.default_rng(SEED)
    # linear model: W[F, C], b[C]
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights.bin
    # magic(4), F(4), C(4), mean[F], std[F], W[F*C], b[C] all float32 little-endian
    out = struct.pack("<3i", MAGIC, F, C)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 20 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 12 + (size_t)F * 4 * 2 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    float *mean = (float *)(wb + 12);
    float *std  = mean + F;
    float *W    = std + F;
    float *b    = W + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // global stats
        float sum = 0, sum2 = 0, minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v*v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean_x = sum / 64.0f;
        float var_x = sum2 / 64.0f - mean_x * mean_x;
        float std_x = var_x > 0 ? sqrtf(var_x) : 0.0f;

        feat[0] = mean_x;
        feat[1] = std_x;
        feat[2] = maxv - minv;

        // first differences
        float d1[63];
        float sum_d1 = 0, sum_d1_2 = 0, max_abs_d1 = 0;
        for (int j = 0; j < 63; j++) {
            float d = xf[j+1] - xf[j];
            d1[j] = d;
            sum_d1 += d;
            sum_d1_2 += d*d;
            float ad = fabsf(d);
            if (ad > max_abs_d1) max_abs_d1 = ad;
        }
        float mean_d1 = sum_d1 / 63.0f;
        float var_d1 = sum_d1_2 / 63.0f - mean_d1 * mean_d1;
        feat[3] = mean_d1;
        feat[4] = var_d1 > 0 ? sqrtf(var_d1) : 0.0f;
        feat[5] = max_abs_d1;

        // second differences
        float d2[62];
        float sum_d2 = 0, sum_d2_2 = 0, max_abs_d2 = 0;
        for (int j = 0; j < 62; j++) {
            float d = d1[j+1] - d1[j];
            d2[j] = d;
            sum_d2 += d;
            sum_d2_2 += d*d;
            float ad = fabsf(d);
            if (ad > max_abs_d2) max_abs_d2 = ad;
        }
        float mean_d2 = sum_d2 / 62.0f;
        float var_d2 = sum_d2_2 / 62.0f - mean_d2 * mean_d2;
        feat[6] = mean_d2;
        feat[7] = var_d2 > 0 ? sqrtf(var_d2) : 0.0f;
        feat[8] = max_abs_d2;

        // 8 window variances
        for (int w = 0; w < 8; w++) {
            float wsum = 0, wsum2 = 0;
            for (int j = 0; j < 8; j++) {
                float v = xf[w*8 + j];
                wsum += v; wsum2 += v*v;
            }
            float wmean = wsum / 8.0f;
            float wvar = wsum2 / 8.0f - wmean * wmean;
            feat[9 + w] = wvar;
        }

        // autocorrelations at lags 1,2,4
        if (var_x > 0) {
            for (int li = 0; li < 3; li++) {
                int lag = (li == 0) ? 1 : (li == 1 ? 2 : 4);
                float corr = 0;
                for (int j = 0; j < 64 - lag; j++) {
                    corr += (xf[j] - mean_x) * (xf[j + lag] - mean_x);
                }
                feat[17 + li] = corr / (var_x * (64 - lag));
            }
        } else {
            feat[17] = feat[18] = feat[19] = 0.0f;
        }

        // normalize
        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - mean[f]) / std[f];
        }

        // linear scores
        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < F; f++) {
            scores[0] += feat[f] * W[f * C + 0];
            scores[1] += feat[f] * W[f * C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```