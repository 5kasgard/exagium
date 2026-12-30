```hypothesis
The "tsfeat" family extracts 16 handcrafted time-series features (mean, std, min, max, range, first/second difference statistics, zero-crossing rate, lag-1 autocorrelation) from each 64-byte window, then trains a small MLP (one hidden layer of 16 ReLU units) on these features. The anomalies (spike, level shift, frequency change) strongly affect these statistics, so a non-linear classifier on this low-dimensional space should exceed label-linear's accuracy (which uses only raw bytes) while keeping inference fast (~10k instructions). If dev accuracy is below 0.97, the feature set is insufficient for this task.
```

```python
"""tsfeat family: handcrafted time-series features + small MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x54534654, F, H, C; float32 feature_means[F], feature_stds[F];
         W1[F][W], b1[W]; if H>0: W2[H][C], b2[C] (W=H if H else C)."""
import json, math, struct, sys

import numpy as np

F = 16          # number of handcrafted features
H = 16          # hidden units (0 = logistic regression)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x_bytes):
    """x_bytes: length-64 bytes object -> float32 array of 16 features."""
    x = np.frombuffer(x_bytes, dtype=np.uint8).astype(np.float32)
    # 1-5: basic stats
    mean = x.mean()
    std = x.std()
    xmax = x.max()
    xmin = x.min()
    rng = xmax - xmin
    # first differences
    d1 = x[1:] - x[:-1]                 # 63
    mean_d1 = d1.mean()
    std_d1 = d1.std()
    max_d1 = d1.max()
    min_d1 = d1.min()
    mean_abs_d1 = np.abs(d1).mean()
    max_abs_d1 = np.abs(d1).max()
    # second differences
    d2 = d1[1:] - d1[:-1]               # 62
    mean_d2 = d2.mean()
    std_d2 = d2.std()
    max_abs_d2 = np.abs(d2).max()
    # zero-crossing rate of (x - mean)
    z = x - mean
    zcr = np.sum((z[:-1] * z[1:]) < 0) / 63.0
    # autocorrelation at lag 1
    num = np.sum(z[:-1] * z[1:])
    den = np.sum(z * z)
    acf1 = num / den if den != 0 else 0.0
    return np.array([mean, std, xmax, xmin, rng,
                     mean_d1, std_d1, max_d1, min_d1, mean_abs_d1, max_abs_d1,
                     mean_d2, std_d2, max_abs_d2,
                     zcr, acf1], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    X_bytes = train_recs
    y = np.array([r[0] for r in key_recs], dtype=np.int64)
    C = card["classes"]
    n = len(X_bytes)
    # Compute features
    Z = np.stack([compute_features(rec) for rec in X_bytes], axis=0)  # (n, F)
    # Normalize features
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std
    Z = Z.astype(np.float32)
    # Model init
    rng = np.random.default_rng(SEED)
    W = H if H else C
    W1 = (rng.uniform(-1, 1, (F, W)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    if H:
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def softmax_grad(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = softmax_grad(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0),
                         h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = softmax_grad(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Pack weights
    magic = 0x54534654  # "TSFT"
    out = struct.pack("<4i", magic, F, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes()
    out += params[1].astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes()
        out += params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* tsfeat family inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x54534654, int32 F, H, C; float32 feat_mean[F], feat_std[F];
 *                 W1[F][W], b1[W]; if H>0: W2[H][C], b2[C] (W=H else C). */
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

static void compute_features(const unsigned char *bytes, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)bytes[i];
    // 1-5: basic stats
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    float std = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; std += d * d; }
    std = sqrtf(std / 64.0f);
    float xmax = x[0], xmin = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] > xmax) xmax = x[i];
        if (x[i] < xmin) xmin = x[i];
    }
    float rng = xmax - xmin;
    // first differences
    float d1[63];
    for (int i = 0; i < 63; i++) d1[i] = x[i+1] - x[i];
    float mean_d1 = 0.0f;
    for (int i = 0; i < 63; i++) mean_d1 += d1[i];
    mean_d1 /= 63.0f;
    float std_d1 = 0.0f;
    for (int i = 0; i < 63; i++) { float d = d1[i] - mean_d1; std_d1 += d * d; }
    std_d1 = sqrtf(std_d1 / 63.0f);
    float max_d1 = d1[0], min_d1 = d1[0];
    float mean_abs_d1 = 0.0f, max_abs_d1 = fabsf(d1[0]);
    for (int i = 1; i < 63; i++) {
        if (d1[i] > max_d1) max_d1 = d1[i];
        if (d1[i] < min_d1) min_d1 = d1[i];
        float ad = fabsf(d1[i]);
        mean_abs_d1 += ad;
        if (ad > max_abs_d1) max_abs_d1 = ad;
    }
    mean_abs_d1 /= 63.0f;
    // second differences
    float d2[62];
    for (int i = 0; i < 62; i++) d2[i] = d1[i+1] - d1[i];
    float mean_d2 = 0.0f;
    for (int i = 0; i < 62; i++) mean_d2 += d2[i];
    mean_d2 /= 62.0f;
    float std_d2 = 0.0f;
    for (int i = 0; i < 62; i++) { float d = d2[i] - mean_d2; std_d2 += d * d; }
    std_d2 = sqrtf(std_d2 / 62.0f);
    float max_abs_d2 = fabsf(d2[0]);
    for (int i = 1; i < 62; i++) {
        float ad = fabsf(d2[i]);
        if (ad > max_abs_d2) max_abs_d2 = ad;
    }
    // zero-crossing rate of (x - mean)
    int zcr_count = 0;
    float prev = x[0] - mean;
    for (int i = 1; i < 64; i++) {
        float cur = x[i] - mean;
        if (prev * cur < 0.0f) zcr_count++;
        prev = cur;
    }
    float zcr = (float)zcr_count / 63.0f;
    // autocorrelation at lag 1
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 63; i++) {
        float a = x[i] - mean;
        float b = x[i+1] - mean;
        num += a * b;
        den += a * a;
    }
    float acf1 = (den != 0.0f) ? num / den : 0.0f;
    // pack
    feat[0] = mean; feat[1] = std; feat[2] = xmax; feat[3] = xmin; feat[4] = rng;
    feat[5] = mean_d1; feat[6] = std_d1; feat[7] = max_d1; feat[8] = min_d1;
    feat[9] = mean_abs_d1; feat[10] = max_abs_d1;
    feat[11] = mean_d2; feat[12] = std_d2; feat[13] = max_abs_d2;
    feat[14] = zcr; feat[15] = acf1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54534654) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 16 || C != 2 || H < 0 || H > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int W = H ? H : C;
    long expected = 16L + 4L * (2L * F + (long)F * W + W + (H ? (long)H * C + C : 0));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + F;
    const float *W1 = feat_std + F;
    const float *b1 = W1 + (long)F * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // normalize
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int f = 0; f < F; f++) sum += feat[f] * W1[(long)f * W + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                scores[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int f = 0; f < F; f++) sum += feat[f] * W1[(long)f * W + c];
                scores[c] = sum;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```