```hypothesis
Family: anomfeat-linear. Handcrafted global features (mean, std, differences, autocorr, peaks) capture spike, level-shift, and frequency-change anomalies better than per-position z-scoring alone. A logistic regression on 84 features (64 per-position z-scores + 20 standardized global stats) should exceed label-linear's 0.9695 dev accuracy with minimal inference cost (~2k instructions/item). Failure: dev accuracy ≤ 0.970.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'
D = 64
F_POS = 64
F_GLOB = 20
FEAT_DIM = F_POS + F_GLOB
C = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def global_features(x):  # x: (n, 64) uint8 -> (n, 20) float32
    xf = x.astype(np.float32)
    n = xf.shape[0]
    feats = np.zeros((n, F_GLOB), np.float32)
    mean = xf.mean(axis=1)
    std = xf.std(axis=1) + 1e-6
    feats[:, 0] = mean
    feats[:, 1] = std
    feats[:, 2] = xf.max(axis=1)
    feats[:, 3] = xf.min(axis=1)
    diff1 = xf[:, 1:] - xf[:, :-1]           # (n, 63)
    feats[:, 4] = diff1.mean(axis=1)
    feats[:, 5] = diff1.std(axis=1)
    feats[:, 6] = diff1.max(axis=1)
    feats[:, 7] = diff1.min(axis=1)
    ad1 = np.abs(diff1)
    feats[:, 8] = ad1.mean(axis=1)
    feats[:, 9] = ad1.max(axis=1)
    diff2 = diff1[:, 1:] - diff1[:, :-1]     # (n, 62)
    feats[:, 10] = diff2.mean(axis=1)
    feats[:, 11] = diff2.std(axis=1)
    feats[:, 12] = np.abs(diff2).max(axis=1)
    # autocorr lags 1,2,3
    xc = xf - mean[:, None]
    var = (xc * xc).sum(axis=1) + 1e-6
    for lag, col in [(1, 13), (2, 14), (3, 15)]:
        feats[:, col] = (xc[:, :-lag] * xc[:, lag:]).sum(axis=1) / var
    # zero-crossing rate of centered signal
    zc = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1).astype(np.float32)
    feats[:, 16] = zc / 63.0
    # peaks and valleys
    peaks = ((xf[:, 1:-1] > xf[:, :-2]) & (xf[:, 1:-1] > xf[:, 2:])).sum(axis=1)
    valleys = ((xf[:, 1:-1] < xf[:, :-2]) & (xf[:, 1:-1] < xf[:, 2:])).sum(axis=1)
    feats[:, 17] = peaks.astype(np.float32)
    feats[:, 18] = valleys.astype(np.float32)
    feats[:, 19] = feats[:, 2] - feats[:, 3]  # range
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # per-position stats
    pos_mean = X.mean(axis=0).astype(np.float32)
    pos_std = X.std(axis=0).astype(np.float32) + 1e-6
    # global features
    G = global_features(X)
    glob_mean = G.mean(axis=0).astype(np.float32)
    glob_std = G.std(axis=0).astype(np.float32) + 1e-6
    # standardized features
    Z_pos = ((X.astype(np.float32) - pos_mean) / pos_std).astype(np.float32)
    Z_glob = ((G - glob_mean) / glob_std).astype(np.float32)
    Z = np.concatenate([Z_pos, Z_glob], axis=1)  # (n, 84)
    # logistic regression
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (FEAT_DIM, C)) * math.sqrt(6.0 / FEAT_DIM)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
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
    out = struct.pack("<5I", MAGIC, D, F_POS, F_GLOB, C)
    out += pos_mean.astype("<f4").tobytes()
    out += pos_std.astype("<f4").tobytes()
    out += glob_mean.astype("<f4").tobytes()
    out += glob_std.astype("<f4").tobytes()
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

static void compute_global(const unsigned char *x, float *feat,
                           const float *glob_mean, const float *glob_std) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = xf[i] - mean; var += d * d; }
    float std = sqrtf(var / 64.0f) + 1e-6f;
    float diff1[63];
    for (int i = 0; i < 63; i++) diff1[i] = xf[i+1] - xf[i];
    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff1[i+1] - diff1[i];
    float raw[20];
    raw[0] = mean;
    raw[1] = std;
    raw[2] = xf[0]; raw[3] = xf[0];
    for (int i = 1; i < 64; i++) {
        if (xf[i] > raw[2]) raw[2] = xf[i];
        if (xf[i] < raw[3]) raw[3] = xf[i];
    }
    float sum_d1 = 0.0f, sum_ad1 = 0.0f, max_d1 = diff1[0], min_d1 = diff1[0], max_ad1 = fabsf(diff1[0]);
    for (int i = 0; i < 63; i++) {
        sum_d1 += diff1[i];
        float ad = fabsf(diff1[i]);
        sum_ad1 += ad;
        if (diff1[i] > max_d1) max_d1 = diff1[i];
        if (diff1[i] < min_d1) min_d1 = diff1[i];
        if (ad > max_ad1) max_ad1 = ad;
    }
    raw[4] = sum_d1 / 63.0f;
    float var_d1 = 0.0f;
    for (int i = 0; i < 63; i++) { float d = diff1[i] - raw[4]; var_d1 += d * d; }
    raw[5] = sqrtf(var_d1 / 63.0f);
    raw[6] = max_d1;
    raw[7] = min_d1;
    raw[8] = sum_ad1 / 63.0f;
    raw[9] = max_ad1;
    float sum_d2 = 0.0f, max_ad2 = fabsf(diff2[0]);
    for (int i = 0; i < 62; i++) {
        sum_d2 += diff2[i];
        float ad = fabsf(diff2[i]);
        if (ad > max_ad2) max_ad2 = ad;
    }
    raw[10] = sum_d2 / 62.0f;
    float var_d2 = 0.0f;
    for (int i = 0; i < 62; i++) { float d = diff2[i] - raw[10]; var_d2 += d * d; }
    raw[11] = sqrtf(var_d2 / 62.0f);
    raw[12] = max_ad2;
    // autocorr lags 1,2,3
    float var_x = var;
    for (int lag = 1; lag <= 3; lag++) {
        float num = 0.0f;
        for (int i = 0; i < 64 - lag; i++) num += (xf[i] - mean) * (xf[i+lag] - mean);
        raw[12 + lag] = num / var_x;
    }
    // zero-crossing rate of centered signal
    int zc = 0;
    for (int i = 0; i < 63; i++) if ((xf[i] - mean) * (xf[i+1] - mean) < 0.0f) zc++;
    raw[16] = (float)zc / 63.0f;
    // peaks and valleys
    int peaks = 0, valleys = 0;
    for (int i = 1; i < 63; i++) {
        if (xf[i] > xf[i-1] && xf[i] > xf[i+1]) peaks++;
        if (xf[i] < xf[i-1] && xf[i] < xf[i+1]) valleys++;
    }
    raw[17] = (float)peaks;
    raw[18] = (float)valleys;
    raw[19] = raw[2] - raw[3];
    // standardize
    for (int i = 0; i < 20; i++) feat[i] = (raw[i] - glob_mean[i]) / glob_std[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F_POS = hd[2], F_GLOB = hd[3], C = hd[4];
    if (d != 64 || F_POS != 64 || F_GLOB != 20 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    int FEAT_DIM = F_POS + F_GLOB;
    size_t expected = 20 + (64+64+20+20 + FEAT_DIM*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    float *ptr = (float *)(wb + 20);
    float *pos_mean = ptr; ptr += 64;
    float *pos_std  = ptr; ptr += 64;
    float *glob_mean = ptr; ptr += 20;
    float *glob_std  = ptr; ptr += 20;
    float *W = ptr; ptr += FEAT_DIM * C;
    float *b = ptr;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat_pos[64], feat_glob[20], feat[84], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < 64; j++) feat_pos[j] = ((float)xi[j] - pos_mean[j]) / pos_std[j];
        compute_global(xi, feat_glob, glob_mean, glob_std);
        for (int j = 0; j < 64; j++) feat[j] = feat_pos[j];
        for (int j = 0; j < 20; j++) feat[64 + j] = feat_glob[j];
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < FEAT_DIM; j++) sum += feat[j] * W[(size_t)j * C + c];
            scores[c] = sum;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```