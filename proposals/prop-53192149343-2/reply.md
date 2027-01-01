```hypothesis
Family: anomfeat_mlp. Compute 16 handcrafted time-series features per 64-byte window (mean, std, min, max, 1st/2nd diff stats, autocorr lags 1-3, outlier fractions) then a tiny MLP (16 ReLU hidden units). Features capture spike, level-shift, and frequency-change anomalies better than per-byte linear models. Expect >0.97 dev accuracy at ~5k ins/item. If accuracy ≤0.9695 (label-linear best), the feature set is insufficient.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
HIDDEN = 16
FEAT_DIM = 16
MAGIC = 0x414E4F4D  # "ANOM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):  # x: (64,) uint8
    xf = x.astype(np.float32)
    # 1-4: mean, std, min, max
    mean = xf.mean()
    std = xf.std() + 1e-8
    f = [mean, std, xf.min(), xf.max()]
    # 5-7: first diff
    d1 = xf[1:] - xf[:-1]
    f += [d1.mean(), d1.std(), np.abs(d1).max()]
    # 8-10: second diff
    d2 = xf[2:] - 2*xf[1:-1] + xf[:-2]
    f += [d2.mean(), d2.std(), np.abs(d2).max()]
    # 11-13: autocorr lags 1,2,3
    xc = xf - mean
    var = (xc*xc).sum()
    for lag in (1,2,3):
        f.append((xc[:-lag]*xc[lag:]).sum() / var if var > 0 else 0.0)
    # 14-15: outlier fractions (>mean+3std, <mean-3std)
    f += [np.mean(xf > mean + 3*std), np.mean(xf < mean - 3*std)]
    return np.array(f, dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_raw.shape[0]

    # Feature extraction
    X_feat = np.stack([extract_features(X_raw[i]) for i in range(n)])
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0) + 1e-8
    X = (X_feat - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # MLP: FEAT_DIM -> HIDDEN -> C
    W1 = (rng.uniform(-1, 1, (FEAT_DIM, HIDDEN)) * math.sqrt(6.0 / FEAT_DIM)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights
    out = struct.pack("<4i", MAGIC, FEAT_DIM, HIDDEN, C)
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

static void extract_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = xf[i] - mean; var += d*d; }
    float std = sqrtf(var / 64.0f) + 1e-8f;
    float mn = xf[0], mx = xf[0];
    for (int i = 1; i < 64; i++) { if (xf[i] < mn) mn = xf[i]; if (xf[i] > mx) mx = xf[i]; }
    feat[0] = mean; feat[1] = std; feat[2] = mn; feat[3] = mx;
    float d1[63], d1_mean = 0, d1_var = 0, d1_maxabs = 0;
    for (int i = 0; i < 63; i++) { d1[i] = xf[i+1] - xf[i]; d1_mean += d1[i]; }
    d1_mean /= 63.0f;
    for (int i = 0; i < 63; i++) { float d = d1[i] - d1_mean; d1_var += d*d; if (fabsf(d1[i]) > d1_maxabs) d1_maxabs = fabsf(d1[i]); }
    feat[4] = d1_mean; feat[5] = sqrtf(d1_var / 63.0f); feat[6] = d1_maxabs;
    float d2[62], d2_mean = 0, d2_var = 0, d2_maxabs = 0;
    for (int i = 0; i < 62; i++) { d2[i] = xf[i+2] - 2*xf[i+1] + xf[i]; d2_mean += d2[i]; }
    d2_mean /= 62.0f;
    for (int i = 0; i < 62; i++) { float d = d2[i] - d2_mean; d2_var += d*d; if (fabsf(d2[i]) > d2_maxabs) d2_maxabs = fabsf(d2[i]); }
    feat[7] = d2_mean; feat[8] = sqrtf(d2_var / 62.0f); feat[9] = d2_maxabs;
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = xf[i] - mean;
    float var_sum = 0;
    for (int i = 0; i < 64; i++) var_sum += xc[i]*xc[i];
    for (int lag = 1; lag <= 3; lag++) {
        float num = 0;
        for (int i = 0; i < 64 - lag; i++) num += xc[i] * xc[i+lag];
        feat[9+lag] = (var_sum > 0) ? num / var_sum : 0.0f;
    }
    int cnt_hi = 0, cnt_lo = 0;
    float hi_th = mean + 3*std, lo_th = mean - 3*std;
    for (int i = 0; i < 64; i++) { if (xf[i] > hi_th) cnt_hi++; if (xf[i] < lo_th) cnt_lo++; }
    feat[13] = cnt_hi / 64.0f; feat[14] = cnt_lo / 64.0f;
    feat[15] = 0.0f; // placeholder to keep 16 features (last unused)
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int FEAT_DIM = hd[1], HIDDEN = hd[2], C = hd[3];
    if (FEAT_DIM != 16 || HIDDEN != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + 4L*(FEAT_DIM + FEAT_DIM + FEAT_DIM*HIDDEN + HIDDEN + HIDDEN*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + FEAT_DIM;
    const float *W1 = feat_std + FEAT_DIM;
    const float *b1 = W1 + (long)FEAT_DIM * HIDDEN;
    const float *W2 = b1 + HIDDEN;
    const float *b2 = W2 + (long)HIDDEN * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[FEAT_DIM], hidden[HIDDEN], logits[C];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat);
        for (int j = 0; j < FEAT_DIM; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        for (int h = 0; h < HIDDEN; h++) {
            float sum = b1[h];
            for (int j = 0; j < FEAT_DIM; j++) sum += feat[j] * W1[(long)j * HIDDEN + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < HIDDEN; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```