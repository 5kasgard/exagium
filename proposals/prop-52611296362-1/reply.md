```hypothesis
Family: anomfeat-mlp (anomaly-specific features + small MLP).
Why: The data are 64-sample quantized sinusoids with three anomaly types (spike, level shift, frequency change). Per-byte features (label-linear) miss temporal structure. Hand-crafted features (differences, rolling stats, autocorrelation, percentiles) capture these anomalies directly. A 32-unit ReLU MLP on ~42 features adds minimal cost but models non-linear interactions. Expect >0.98 dev accuracy at ~2k instructions/item.
Failure signal: Dev accuracy ≤ label-linear (≈0.92) or instructions >5k/item.
```
```python
"""anomfeat-mlp: anomaly detection via temporal features + 1-hidden-layer MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Features (42): global stats(4), diff1 stats(5), diff2 stats(5), rolling mean/std(16),
percentiles(5), autocorr lags 1,2,4,8,16(5), zero-cross rate(1), peak-to-peak(1).
Standardized per feature on training set. MLP: 42->32(ReLU)->2(softmax). Adam lr=3e-3, L2=1e-4.
Exports: magic(0x414E4F46), n_feat, H, C, feat_mean[n_feat], feat_std[n_feat],
W1[n_feat][H], b1[H], W2[H][C], b2[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # "ANOF"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8 -> (n, 42) float32
    n = X.shape[0]
    f = np.zeros((n, 42), dtype=np.float32)
    x = X.astype(np.float32)
    # 0-3: global mean, std, min, max
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    f[:, 2] = x.min(axis=1)
    f[:, 3] = x.max(axis=1)
    # first differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    f[:, 4] = d1.mean(axis=1)
    f[:, 5] = d1.std(axis=1)
    f[:, 6] = d1.min(axis=1)
    f[:, 7] = d1.max(axis=1)
    f[:, 8] = np.abs(d1).max(axis=1)
    # second differences
    d2 = d1[:, 1:] - d1[:, :-1]  # (n, 62)
    f[:, 9] = d2.mean(axis=1)
    f[:, 10] = d2.std(axis=1)
    f[:, 11] = d2.min(axis=1)
    f[:, 12] = d2.max(axis=1)
    f[:, 13] = np.abs(d2).max(axis=1)
    # rolling mean/std, window=8, stride=8 -> 8 windows
    for w in range(8):
        seg = x[:, w*8:(w+1)*8]
        f[:, 14 + w] = seg.mean(axis=1)
        f[:, 22 + w] = seg.std(axis=1)
    # percentiles (approximate via sort)
    xs = np.sort(x, axis=1)
    f[:, 30] = xs[:, 6]   # ~10% (6.4)
    f[:, 31] = xs[:, 16]  # ~25% (16)
    f[:, 32] = xs[:, 32]  # ~50% (32)
    f[:, 33] = xs[:, 48]  # ~75% (48)
    f[:, 34] = xs[:, 57]  # ~90% (57.6)
    # autocorrelation at lags 1,2,4,8,16
    for li, lag in enumerate([1, 2, 4, 8, 16]):
        x_lag = x[:, lag:]
        x_curr = x[:, :-lag]
        num = (x_curr * x_lag).sum(axis=1) - n * f[:, 0] * f[:, 0]  # approximation
        den = (x_curr * x_curr).sum(axis=1) - n * f[:, 0] * f[:, 0] + 1e-8
        f[:, 35 + li] = num / den
    # zero-crossing rate of first diff
    f[:, 40] = ((d1[:, 1:] * d1[:, :-1]) < 0).sum(axis=1) / 62.0
    # peak-to-peak
    f[:, 41] = f[:, 3] - f[:, 2]
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X.shape[1] == 64
    # Features
    F = extract_features(X)  # (n, 42)
    n, D = F.shape
    # Standardize features
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)
    # MLP init
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Pack weights
    out = struct.pack("<4i", MAGIC, D, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* anomfeat-mlp inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights format (LE): magic(0x414E4F46), D, H, C,
 * feat_mean[D], feat_std[D], W1[D][H], b1[H], W2[H][C], b2[C] (all float32). */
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
    if (nw < 16 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || D != 42 || H != 32) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (2L*D + (long)D*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += D;
    const float *feat_std = p; p += D;
    const float *W1 = p; p += (long)D * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *tmp = malloc(sizeof(float) * 64);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // Convert to float
        for (int j = 0; j < 64; j++) tmp[j] = (float)xi[j];
        // Global stats
        float sum = 0, sum2 = 0, mn = 255, mx = 0;
        for (int j = 0; j < 64; j++) { float v = tmp[j]; sum += v; sum2 += v*v; if (v < mn) mn = v; if (v > mx) mx = v; }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean*mean);
        feat[0] = (mean - feat_mean[0]) / feat_std[0];
        feat[1] = (std - feat_mean[1]) / feat_std[1];
        feat[2] = (mn - feat_mean[2]) / feat_std[2];
        feat[3] = (mx - feat_mean[3]) / feat_std[3];
        // First differences
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = tmp[j+1] - tmp[j];
        sum = 0; sum2 = 0; mn = 1e9; mx = -1e9; float maxabs = 0;
        for (int j = 0; j < 63; j++) { float v = d1[j]; sum += v; sum2 += v*v; if (v < mn) mn = v; if (v > mx) mx = v; if (fabsf(v) > maxabs) maxabs = fabsf(v); }
        feat[4] = (sum/63.0f - feat_mean[4]) / feat_std[4];
        feat[5] = (sqrtf(sum2/63.0f - (sum/63.0f)*(sum/63.0f)) - feat_mean[5]) / feat_std[5];
        feat[6] = (mn - feat_mean[6]) / feat_std[6];
        feat[7] = (mx - feat_mean[7]) / feat_std[7];
        feat[8] = (maxabs - feat_mean[8]) / feat_std[8];
        // Second differences
        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];
        sum = 0; sum2 = 0; mn = 1e9; mx = -1e9; maxabs = 0;
        for (int j = 0; j < 62; j++) { float v = d2[j]; sum += v; sum2 += v*v; if (v < mn) mn = v; if (v > mx) mx = v; if (fabsf(v) > maxabs) maxabs = fabsf(v); }
        feat[9] = (sum/62.0f - feat_mean[9]) / feat_std[9];
        feat[10] = (sqrtf(sum2/62.0f - (sum/62.0f)*(sum/62.0f)) - feat_mean[10]) / feat_std[10];
        feat[11] = (mn - feat_mean[11]) / feat_std[11];
        feat[12] = (mx - feat_mean[12]) / feat_std[12];
        feat[13] = (maxabs - feat_mean[13]) / feat_std[13];
        // Rolling mean/std (window=8, stride=8)
        for (int w = 0; w < 8; w++) {
            sum = 0; sum2 = 0;
            for (int j = 0; j < 8; j++) { float v = tmp[w*8 + j]; sum += v; sum2 += v*v; }
            float rm = sum / 8.0f;
            float rs = sqrtf(sum2 / 8.0f - rm*rm);
            feat[14 + w] = (rm - feat_mean[14 + w]) / feat_std[14 + w];
            feat[22 + w] = (rs - feat_mean[22 + w]) / feat_std[22 + w];
        }
        // Percentiles (approximate via partial sort - simple selection)
        float sorted[64];
        memcpy(sorted, tmp, 64*sizeof(float));
        for (int a = 0; a < 64; a++) for (int b = a+1; b < 64; b++) if (sorted[b] < sorted[a]) { float t=sorted[a]; sorted[a]=sorted[b]; sorted[b]=t; }
        float perc_idx[5] = {6, 16, 32, 48, 57};
        for (int pi = 0; pi < 5; pi++) {
            feat[30 + pi] = (sorted[(int)perc_idx[pi]] - feat_mean[30 + pi]) / feat_std[30 + pi];
        }
        // Autocorrelation at lags 1,2,4,8,16
        for (int li = 0; li < 5; li++) {
            int lag = (li==0?1:li==1?2:li==2?4:li==3?8:16);
            float num = 0, den = 0;
            for (int j = 0; j < 64 - lag; j++) {
                num += (tmp[j] - mean) * (tmp[j+lag] - mean);
                den += (tmp[j] - mean) * (tmp[j] - mean);
            }
            float ac = (den > 1e-8) ? num / den : 0;
            feat[35 + li] = (ac - feat_mean[35 + li]) / feat_std[35 + li];
        }
        // Zero-crossing rate of first diff
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0) zc++;
        feat[40] = ((float)zc / 62.0f - feat_mean[40]) / feat_std[40];
        // Peak-to-peak
        feat[41] = ((mx - mn) - feat_mean[41]) / feat_std[41];
        // MLP forward: hidden = ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int d = 0; d < D; d++) acc += feat[d] * W1[(long)d * H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        // Logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }
        // Argmax (first max wins)
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```