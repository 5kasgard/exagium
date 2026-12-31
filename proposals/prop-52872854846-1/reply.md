```hypothesis
Family: label-tsfeat (time-series feature extractor + tiny MLP). The 64-sample windows are quantized sinusoids; anomalies are spikes, level shifts, or frequency changes. Hand-crafted features (mean, variance, differences, zero-crossings, half-window stats) capture these invariants better than per-byte linear weights. A 16-feature → 32-ReLU → 2-logit MLP adds negligible compute (≈1.6k FLOPs/item) but should lift accuracy. If dev accuracy ≤ label-linear, the features are insufficient.
```
```python
"""label-tsfeat: fixed 16 hand-crafted features + 1-hidden-layer MLP (ReLU).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H = 32  # hidden units

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float32)  # 0..255
    # basic stats
    mean = x.mean(axis=1)
    std = x.std(axis=1)
    mn = x.min(axis=1)
    mx = x.max(axis=1)
    rng = mx - mn
    # first differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    mean_d1 = d1.mean(axis=1)
    std_d1 = d1.std(axis=1)
    max_abs_d1 = np.abs(d1).max(axis=1)
    # second differences
    d2 = d1[:, 1:] - d1[:, :-1]  # (n, 62)
    mean_d2 = d2.mean(axis=1)
    std_d2 = d2.std(axis=1)
    # zero-crossing rate of d1 (sign changes)
    zc = ((d1[:, 1:] * d1[:, :-1]) < 0).sum(axis=1).astype(np.float32) / 62.0
    # autocorrelation at lag 1 (Pearson on x_t, x_{t+1})
    x1 = x[:, :-1]
    x2 = x[:, 1:]
    x1c = x1 - x1.mean(axis=1, keepdims=True)
    x2c = x2 - x2.mean(axis=1, keepdims=True)
    num = (x1c * x2c).sum(axis=1)
    den = np.sqrt((x1c**2).sum(axis=1) * (x2c**2).sum(axis=1)) + 1e-8
    ac1 = num / den
    # half-window stats
    half = d // 2
    mean_h1 = x[:, :half].mean(axis=1)
    mean_h2 = x[:, half:].mean(axis=1)
    std_h1 = x[:, :half].std(axis=1)
    std_h2 = x[:, half:].std(axis=1)
    diff_mean = mean_h1 - mean_h2
    diff_std = std_h1 - std_h2
    # skewness and kurtosis (on centered x)
    xc = x - x.mean(axis=1, keepdims=True)
    m2 = (xc**2).mean(axis=1)
    m3 = (xc**3).mean(axis=1)
    m4 = (xc**4).mean(axis=1)
    skew = m3 / (m2**1.5 + 1e-8)
    kurt = m4 / (m2**2 + 1e-8) - 3.0
    feats = np.column_stack([mean, std, mn, mx, rng,
                             mean_d1, std_d1, max_abs_d1,
                             mean_d2, std_d2,
                             zc, ac1,
                             diff_mean, diff_std,
                             skew, kurt]).astype(np.float32)
    return feats  # (n, 16)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    F = extract_features(X)  # (n, 16)
    n, k = F.shape
    assert k == 16
    rng = np.random.default_rng(SEED)
    # standardize features on training set
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0) + 1e-8
    Z = (F - f_mean) / f_std
    # MLP: 16 -> H (ReLU) -> 2
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            P = np.exp(logits)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0),
                     h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights: magic, n_feat, H, C, f_mean[16], f_std[16], W1[16*H], b1[H], W2[H*2], b2[2]
    magic = 0x5453464D  # 'TSFM'
    out = struct.pack("<4i", magic, k, H, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tsfeat infer.c: ./infer weights.bin in.rec N
 * Computes 16 time-series features, normalizes, runs 16->32 ReLU -> 2 linear. */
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
    if (nw < 16 || hd[0] != 0x5453464D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int k = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || k != 16 || H != 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expect = 16 + 4L * (k + k + k * H + H + H * C + C);
    if (nw != (long)expect) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expect); return 3; }
    const float *p = (const float *)(hd + 4);
    const float *f_mean = p; p += k;
    const float *f_std  = p; p += k;
    const float *W1 = p; p += (long)k * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], hidden[32], logits[2];
    unsigned char buf[64];
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *rec = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld len %u != 64\n", i, len); return 3; }
        // copy to local buffer for faster access
        memcpy(buf, rec, 64);
        // convert to float 0..255
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)buf[j];
        // 1) mean, std, min, max, range
        float sum = 0, mn = 255, mx = 0;
        for (int j = 0; j < 64; j++) { float v = xf[j]; sum += v; if (v < mn) mn = v; if (v > mx) mx = v; }
        float mean = sum / 64.0f;
        float var = 0;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        float std = sqrtf(var / 64.0f);
        feat[0] = mean; feat[1] = std; feat[2] = mn; feat[3] = mx; feat[4] = mx - mn;
        // 2) first differences
        float d1[63];
        float sum_d1 = 0, max_abs_d1 = 0;
        for (int j = 0; j < 63; j++) { d1[j] = xf[j+1] - xf[j]; sum_d1 += d1[j]; float ad = fabsf(d1[j]); if (ad > max_abs_d1) max_abs_d1 = ad; }
        float mean_d1 = sum_d1 / 63.0f;
        float var_d1 = 0;
        for (int j = 0; j < 63; j++) { float d = d1[j] - mean_d1; var_d1 += d * d; }
        float std_d1 = sqrtf(var_d1 / 63.0f);
        feat[5] = mean_d1; feat[6] = std_d1; feat[7] = max_abs_d1;
        // 3) second differences
        float d2[62];
        float sum_d2 = 0;
        for (int j = 0; j < 62; j++) { d2[j] = d1[j+1] - d1[j]; sum_d2 += d2[j]; }
        float mean_d2 = sum_d2 / 62.0f;
        float var_d2 = 0;
        for (int j = 0; j < 62; j++) { float d = d2[j] - mean_d2; var_d2 += d * d; }
        float std_d2 = sqrtf(var_d2 / 62.0f);
        feat[8] = mean_d2; feat[9] = std_d2;
        // 4) zero-crossing rate of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0) zc++;
        feat[10] = (float)zc / 62.0f;
        // 5) autocorrelation lag 1
        float x1c[63], x2c[63];
        float mean_x1 = 0, mean_x2 = 0;
        for (int j = 0; j < 63; j++) { mean_x1 += xf[j]; mean_x2 += xf[j+1]; }
        mean_x1 /= 63.0f; mean_x2 /= 63.0f;
        float num = 0, den1 = 0, den2 = 0;
        for (int j = 0; j < 63; j++) { float a = xf[j] - mean_x1; float b = xf[j+1] - mean_x2; num += a * b; den1 += a * a; den2 += b * b; }
        float ac1 = num / (sqrtf(den1 * den2) + 1e-8f);
        feat[11] = ac1;
        // 6) half-window stats
        float sum_h1 = 0, sum_h2 = 0, var_h1 = 0, var_h2 = 0;
        for (int j = 0; j < 32; j++) sum_h1 += xf[j];
        for (int j = 32; j < 64; j++) sum_h2 += xf[j];
        float mean_h1 = sum_h1 / 32.0f, mean_h2 = sum_h2 / 32.0f;
        for (int j = 0; j < 32; j++) { float d = xf[j] - mean_h1; var_h1 += d * d; }
        for (int j = 32; j < 64; j++) { float d = xf[j] - mean_h2; var_h2 += d * d; }
        float std_h1 = sqrtf(var_h1 / 32.0f), std_h2 = sqrtf(var_h2 / 32.0f);
        feat[12] = mean_h1 - mean_h2; feat[13] = std_h1 - std_h2;
        // 7) skewness, kurtosis
        float m2 = 0, m3 = 0, m4 = 0;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; float d2 = d * d; m2 += d2; m3 += d2 * d; m4 += d2 * d2; }
        m2 /= 64.0f; m3 /= 64.0f; m4 /= 64.0f;
        float skew = m3 / (m2 * sqrtf(m2) + 1e-8f);
        float kurt = m4 / (m2 * m2 + 1e-8f) - 3.0f;
        feat[14] = skew; feat[15] = kurt;
        // normalize
        for (int j = 0; j < 16; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        // hidden layer
        for (int h = 0; h < 32; h++) {
            float acc = b1[h];
            for (int j = 0; j < 16; j++) acc += feat[j] * W1[(long)j * 32 + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        // output layer
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 32; h++) acc += hidden[h] * W2[(long)h * 2 + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```