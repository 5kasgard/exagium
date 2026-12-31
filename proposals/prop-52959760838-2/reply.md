```hypothesis
The family "anofeat2" extracts 20 handcrafted statistical features (mean, variance, first/second differences, autocorrelations up to lag 8) from each 64-sample window, then trains a linear softmax classifier. These features directly target the three anomaly types: level shifts affect mean/variance, spikes affect higher-order differences and max deviation, frequency changes alter autocorrelation structure. A linear model on these features should exceed label-linear's accuracy while being far cheaper than CNNs. If dev accuracy stays below 0.975, the features are insufficient and nonlinear interactions are needed.
```

```python
"""anofeat2: handcrafted features + linear softmax for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # "ANOM"
F = 20  # number of features
C = 2   # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    """Convert 64 uint8 bytes to float32 in [-4, 4]."""
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(x):
    """x: float32 array of length 64. Returns float32 array of length F."""
    # 1-4: basic stats
    mean = x.mean()
    std = x.std() + 1e-8
    rng = x.max() - x.min()
    max_abs_dev = np.abs(x - mean).max()
    # 5: spike count (>3 std from mean)
    spike_cnt = np.sum(np.abs(x - mean) > 3 * std)
    # first differences
    df = x[1:] - x[:-1]          # length 63
    df_mean = df.mean()
    df_std = df.std() + 1e-8
    df_max_abs = np.abs(df).max()
    # second differences
    d2f = df[1:] - df[:-1]       # length 62
    d2f_mean = d2f.mean()
    d2f_std = d2f.std() + 1e-8
    d2f_max_abs = np.abs(d2f).max()
    # autocorrelations lags 1..8
    xc = x - mean
    var = np.sum(xc * xc) + 1e-8
    ac = np.empty(8, dtype=np.float32)
    for lag in range(1, 9):
        ac[lag-1] = np.sum(xc[:-lag] * xc[lag:]) / var
    # pack features
    feats = np.array([
        mean, std, rng, max_abs_dev, spike_cnt,
        df_mean, df_std, df_max_abs,
        d2f_mean, d2f_std, d2f_max_abs,
        *ac
    ], dtype=np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Compute features for all windows
    Z = np.empty((n, F), dtype=np.float32)
    for i in range(n):
        Z[i] = compute_features(dequantize(X_bytes[i]))

    # Normalize features using training statistics
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0) + 1e-8
    Z_norm = (Z - feat_mean) / feat_std

    # Linear softmax classifier (weights: F x C, bias: C)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z_norm[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # Save weights: magic, F, C, feat_mean[F], feat_std[F], W[F*C], b[C]
    out = struct.pack("<3i", MAGIC, F, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anofeat2 inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1) per record. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t*)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 20 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L*F*2 + 4L*F*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *feat_mean = (float*)(hd + 3);
    float *feat_std  = feat_mean + F;
    float *W = feat_std + F;
    float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // dequantize to float
        float f[64];
        for (int j = 0; j < 64; j++) f[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // compute features
        float mean = 0, var = 0, rng = 0, max_abs_dev = 0, spike_cnt = 0;
        for (int j = 0; j < 64; j++) mean += f[j];
        mean /= 64.0f;
        float minv = f[0], maxv = f[0];
        for (int j = 0; j < 64; j++) {
            float d = f[j] - mean;
            var += d*d;
            if (f[j] < minv) minv = f[j];
            if (f[j] > maxv) maxv = f[j];
            float ad = fabsf(d);
            if (ad > max_abs_dev) max_abs_dev = ad;
        }
        var /= 64.0f;
        float std = sqrtf(var) + 1e-8f;
        rng = maxv - minv;
        for (int j = 0; j < 64; j++) if (fabsf(f[j] - mean) > 3.0f * std) spike_cnt += 1.0f;

        // first differences
        float df[63];
        float df_mean = 0, df_var = 0, df_max_abs = 0;
        for (int j = 0; j < 63; j++) {
            df[j] = f[j+1] - f[j];
            df_mean += df[j];
        }
        df_mean /= 63.0f;
        for (int j = 0; j < 63; j++) {
            float d = df[j] - df_mean;
            df_var += d*d;
            float ad = fabsf(df[j]);
            if (ad > df_max_abs) df_max_abs = ad;
        }
        df_var /= 63.0f;
        float df_std = sqrtf(df_var) + 1e-8f;

        // second differences
        float d2f[62];
        float d2f_mean = 0, d2f_var = 0, d2f_max_abs = 0;
        for (int j = 0; j < 62; j++) {
            d2f[j] = df[j+1] - df[j];
            d2f_mean += d2f[j];
        }
        d2f_mean /= 62.0f;
        for (int j = 0; j < 62; j++) {
            float d = d2f[j] - d2f_mean;
            d2f_var += d*d;
            float ad = fabsf(d2f[j]);
            if (ad > d2f_max_abs) d2f_max_abs = ad;
        }
        d2f_var /= 62.0f;
        float d2f_std = sqrtf(d2f_var) + 1e-8f;

        // autocorrelations lags 1..8
        float ac[8];
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = f[j] - mean;
        float denom = 0;
        for (int j = 0; j < 64; j++) denom += xc[j]*xc[j];
        denom += 1e-8f;
        for (int lag = 1; lag <= 8; lag++) {
            float num = 0;
            for (int j = 0; j < 64 - lag; j++) num += xc[j] * xc[j+lag];
            ac[lag-1] = num / denom;
        }

        // pack features
        float feats[20] = {
            mean, std, rng, max_abs_dev, spike_cnt,
            df_mean, df_std, df_max_abs,
            d2f_mean, d2f_std, d2f_max_abs,
            ac[0], ac[1], ac[2], ac[3], ac[4], ac[5], ac[6], ac[7]
        };

        // normalize
        for (int j = 0; j < F; j++) feats[j] = (feats[j] - feat_mean[j]) / feat_std[j];

        // linear classifier: scores = feats @ W + b
        float scores[2] = {b[0], b[1]};
        for (int j = 0; j < F; j++) {
            scores[0] += feats[j] * W[j*2 + 0];
            scores[1] += feats[j] * W[j*2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```