```hypothesis
Family: label-temporal-feat (linear on 20 handcrafted time-domain features).
Why: Anomalies are spikes, level shifts, frequency changes; these manifest in mean, variance, differences, zero‑crossings, autocorrelation. A linear model on these features captures them better than per‑byte linear model, with far fewer parameters (20 vs 64×256) so faster inference.
Failure: If dev accuracy ≤ label‑linear or if feature extraction cost exceeds budget.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):  # x: float32[64]
    n = 64
    mean = x.mean()
    std = x.std(ddof=0)
    if std == 0: std = 1.0
    f0 = mean
    f1 = std
    f2 = x.max()
    f3 = x.min()
    f4 = f2 - f3
    d1 = x[1:] - x[:-1]               # 63
    f5 = d1.mean()
    f6 = d1.std(ddof=0)
    f7 = d1.max()
    f8 = d1.min()
    f9 = np.abs(d1).max()
    d2 = d1[1:] - d1[:-1]             # 62
    f10 = d2.mean()
    f11 = d2.std(ddof=0)
    f12 = np.abs(d2).max()
    zc = ((d1[:-1] * d1[1:]) < 0).sum()
    f13 = float(zc)
    peaks = ((d1[:-1] > 0) & (d1[1:] < 0)).sum()
    f14 = float(peaks)
    xc = x - mean
    var = (xc * xc).mean()
    if var == 0:
        f15 = f16 = f17 = 0.0
    else:
        f15 = (xc[:-1] * xc[1:]).mean() / var
        f16 = (xc[:-2] * xc[2:]).mean() / var
        f17 = (xc[:-3] * xc[3:]).mean() / var
    f18 = (xc**3).mean() / (std**3) if std != 0 else 0.0
    f19 = (xc**4).mean() / (std**4) - 3.0 if std != 0 else 0.0
    return np.array([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9,
                     f10, f11, f12, f13, f14, f15, f16, f17, f18, f19], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    n = len(X_bytes)
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.zeros((n, d), dtype=np.float32)
    for i, rec in enumerate(X_bytes):
        X[i] = np.frombuffer(rec, dtype=np.uint8).astype(np.float32)
    y = np.array([rec[0] for rec in y_bytes], dtype=np.int64)
    F = 20
    feat = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        feat[i] = extract_features(X[i])
    mean_feat = feat.mean(axis=0)
    std_feat = feat.std(axis=0, ddof=0)
    std_feat[std_feat == 0] = 1.0
    Z = (feat - mean_feat) / std_feat
    rng = np.random.default_rng(SEED)
    W = rng.uniform(-1, 1, (F, C)).astype(np.float32) * math.sqrt(6.0 / F)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    magic = 0x46454154  # "FEAT"
    out = struct.pack("<2I", magic, F)
    out += mean_feat.astype("<f4").tobytes()
    out += std_feat.astype("<f4").tobytes()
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

void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        var += d * d;
    }
    var /= 64.0f;
    float std = sqrtf(var);
    if (std == 0.0f) std = 1.0f;
    float maxv = xf[0], minv = xf[0];
    for (int i = 1; i < 64; i++) {
        if (xf[i] > maxv) maxv = xf[i];
        if (xf[i] < minv) minv = xf[i];
    }
    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;
    feat[4] = maxv - minv;
    float d1[63];
    for (int i = 0; i < 63; i++) d1[i] = xf[i+1] - xf[i];
    float mean_d1 = 0.0f, var_d1 = 0.0f, max_d1 = d1[0], min_d1 = d1[0], max_abs_d1 = fabsf(d1[0]);
    for (int i = 0; i < 63; i++) {
        mean_d1 += d1[i];
        if (d1[i] > max_d1) max_d1 = d1[i];
        if (d1[i] < min_d1) min_d1 = d1[i];
        float ad = fabsf(d1[i]);
        if (ad > max_abs_d1) max_abs_d1 = ad;
    }
    mean_d1 /= 63.0f;
    for (int i = 0; i < 63; i++) {
        float d = d1[i] - mean_d1;
        var_d1 += d * d;
    }
    var_d1 /= 63.0f;
    float std_d1 = sqrtf(var_d1);
    feat[5] = mean_d1;
    feat[6] = std_d1;
    feat[7] = max_d1;
    feat[8] = min_d1;
    feat[9] = max_abs_d1;
    float d2[62];
    for (int i = 0; i < 62; i++) d2[i] = d1[i+1] - d1[i];
    float mean_d2 = 0.0f, var_d2 = 0.0f, max_abs_d2 = fabsf(d2[0]);
    for (int i = 0; i < 62; i++) {
        mean_d2 += d2[i];
        float ad = fabsf(d2[i]);
        if (ad > max_abs_d2) max_abs_d2 = ad;
    }
    mean_d2 /= 62.0f;
    for (int i = 0; i < 62; i++) {
        float d = d2[i] - mean_d2;
        var_d2 += d * d;
    }
    var_d2 /= 62.0f;
    float std_d2 = sqrtf(var_d2);
    feat[10] = mean_d2;
    feat[11] = std_d2;
    feat[12] = max_abs_d2;
    int zc = 0;
    for (int i = 0; i < 62; i++) if (d1[i] * d1[i+1] < 0.0f) zc++;
    feat[13] = (float)zc;
    int peaks = 0;
    for (int i = 0; i < 62; i++) if (d1[i] > 0.0f && d1[i+1] < 0.0f) peaks++;
    feat[14] = (float)peaks;
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = xf[i] - mean;
    float var_x = var;
    float cov1 = 0.0f, cov2 = 0.0f, cov3 = 0.0f;
    for (int i = 0; i < 63; i++) cov1 += xc[i] * xc[i+1];
    for (int i = 0; i < 62; i++) cov2 += xc[i] * xc[i+2];
    for (int i = 0; i < 61; i++) cov3 += xc[i] * xc[i+3];
    cov1 /= 63.0f; cov2 /= 62.0f; cov3 /= 61.0f;
    if (var_x > 0.0f) {
        feat[15] = cov1 / var_x;
        feat[16] = cov2 / var_x;
        feat[17] = cov3 / var_x;
    } else {
        feat[15] = feat[16] = feat[17] = 0.0f;
    }
    float skew = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xc[i];
        skew += d * d * d;
    }
    skew /= 64.0f;
    feat[18] = (std > 0.0f) ? skew / (std * std * std) : 0.0f;
    float kurt = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xc[i];
        kurt += d * d * d * d;
    }
    kurt /= 64.0f;
    feat[19] = (std > 0.0f) ? kurt / (std * std * std * std) - 3.0f : 0.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    uint32_t magic = hdr[0];
    uint32_t F = hdr[1];
    if (magic != 0x46454154 || F != 20) { fprintf(stderr, "bad weights magic or F\n"); return 3; }
    long expected = 8 + (long)(4*F + 2) * 4; // 8 + (4F+2)*4 = 16F+16
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    float *mean_feat = (float *)(wb + 8);
    float *std_feat = mean_feat + F;
    float *W = std_feat + F;
    float *b = W + F*2;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20];
    float scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - mean_feat[j]) / std_feat[j];
        scores[0] = b[0];
        scores[1] = b[1];
        for (int j = 0; j < F; j++) {
            scores[0] += feat[j] * W[j*2 + 0];
            scores[1] += feat[j] * W[j*2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```