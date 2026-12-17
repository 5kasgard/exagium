```hypothesis
Family: label-tsfeat (temporal feature linear classifier). The anomaly types (spike, level shift, frequency change) create distinct temporal signatures — high derivatives, autocorrelation shifts, outliers — that 16 handcrafted features capture better than per-byte linear models. Features: mean, std, min, max, 1st/2nd diff stats, zero-crossing rate, autocorr lags 1/2/4, kurtosis, outlier fraction. Logistic regression on z-scored features. Failure if dev accuracy ≤ label-linear or inference cost > 2× label-linear.
```
```python
import json, math, struct, sys
import numpy as np

N_FEAT = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534631  # 'TSF1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x_bytes):
    x = (x_bytes.astype(np.float64) * (8.0 / 255.0)) - 4.0
    n = 64
    mean = x.mean()
    var = ((x - mean) ** 2).mean()
    std = math.sqrt(var) if var > 0 else 1.0
    xmin, xmax = x.min(), x.max()
    diff = x[1:] - x[:-1]
    mean_abs_diff = np.abs(diff).mean()
    var_diff = ((diff - diff.mean()) ** 2).mean()
    std_diff = math.sqrt(var_diff) if var_diff > 0 else 1.0
    max_abs_diff = np.abs(diff).max()
    diff2 = diff[1:] - diff[:-1]
    mean_abs_diff2 = np.abs(diff2).mean()
    var_diff2 = ((diff2 - diff2.mean()) ** 2).mean()
    std_diff2 = math.sqrt(var_diff2) if var_diff2 > 0 else 1.0
    max_abs_diff2 = np.abs(diff2).max()
    zc = ((diff[:-1] * diff[1:]) < 0).sum()
    zero_cross_rate = zc / 62.0
    xc = x - mean
    denom = (xc * xc).sum()
    if denom > 0:
        ac1 = (xc[:-1] * xc[1:]).sum() / denom
        ac2 = (xc[:-2] * xc[2:]).sum() / denom
        ac4 = (xc[:-4] * xc[4:]).sum() / denom
    else:
        ac1 = ac2 = ac4 = 0.0
    if var > 0:
        kurt = ((xc ** 4).mean() / (var * var)) - 3.0
    else:
        kurt = 0.0
    outliers = (np.abs(xc) > 2.0 * std).sum()
    outlier_frac = outliers / 64.0
    return np.array([
        mean, std, xmin, xmax,
        mean_abs_diff, std_diff, max_abs_diff,
        mean_abs_diff2, std_diff2, max_abs_diff2,
        zero_cross_rate,
        ac1, ac2, ac4,
        kurt, outlier_frac
    ], dtype=np.float64)

def main():
    card = json.load(open(sys.argv[1]))
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    X_bytes = np.frombuffer(b"".join(train_recs), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in key_recs], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    feats = np.stack([compute_features(X_bytes[i]) for i in range(n)]).astype(np.float64)
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = ((feats - feat_mean) / feat_std).astype(np.float32)
    rng = np.random.default_rng(SEED)
    k = N_FEAT
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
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
    out = struct.pack("<4i", MAGIC, 64, N_FEAT, C)
    out += feat_mean.astype(np.float32).tobytes()
    out += feat_std.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += b.astype(np.float32).tobytes()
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

#define N_FEAT 16
#define D 64
#define MAGIC 0x54534631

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
    float x[D];
    for (int i = 0; i < D; i++) x[i] = (bytes[i] * (8.0f / 255.0f)) - 4.0f;
    float mean = 0.0f;
    for (int i = 0; i < D; i++) mean += x[i];
    mean /= D;
    float var = 0.0f;
    for (int i = 0; i < D; i++) { float d = x[i] - mean; var += d * d; }
    var /= D;
    float std = sqrtf(var > 0.0f ? var : 1.0f);
    float xmin = x[0], xmax = x[0];
    for (int i = 1; i < D; i++) { if (x[i] < xmin) xmin = x[i]; if (x[i] > xmax) xmax = x[i]; }
    float diff[63];
    for (int i = 0; i < 63; i++) diff[i] = x[i+1] - x[i];
    float mean_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) mean_abs_diff += fabsf(diff[i]);
    mean_abs_diff /= 63.0f;
    float diff_mean = 0.0f;
    for (int i = 0; i < 63; i++) diff_mean += diff[i];
    diff_mean /= 63.0f;
    float var_diff = 0.0f;
    for (int i = 0; i < 63; i++) { float d = diff[i] - diff_mean; var_diff += d * d; }
    var_diff /= 63.0f;
    float std_diff = sqrtf(var_diff > 0.0f ? var_diff : 1.0f);
    float max_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) { float ad = fabsf(diff[i]); if (ad > max_abs_diff) max_abs_diff = ad; }
    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff[i+1] - diff[i];
    float mean_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) mean_abs_diff2 += fabsf(diff2[i]);
    mean_abs_diff2 /= 62.0f;
    float diff2_mean = 0.0f;
    for (int i = 0; i < 62; i++) diff2_mean += diff2[i];
    diff2_mean /= 62.0f;
    float var_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) { float d = diff2[i] - diff2_mean; var_diff2 += d * d; }
    var_diff2 /= 62.0f;
    float std_diff2 = sqrtf(var_diff2 > 0.0f ? var_diff2 : 1.0f);
    float max_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) { float ad = fabsf(diff2[i]); if (ad > max_abs_diff2) max_abs_diff2 = ad; }
    int zc = 0;
    for (int i = 0; i < 62; i++) if (diff[i] * diff[i+1] < 0.0f) zc++;
    float zero_cross_rate = zc / 62.0f;
    float xc[D];
    for (int i = 0; i < D; i++) xc[i] = x[i] - mean;
    float denom = 0.0f;
    for (int i = 0; i < D; i++) denom += xc[i] * xc[i];
    float ac1 = 0.0f, ac2 = 0.0f, ac4 = 0.0f;
    if (denom > 0.0f) {
        float num1 = 0.0f, num2 = 0.0f, num4 = 0.0f;
        for (int i = 0; i < 63; i++) num1 += xc[i] * xc[i+1];
        for (int i = 0; i < 62; i++) num2 += xc[i] * xc[i+2];
        for (int i = 0; i < 60; i++) num4 += xc[i] * xc[i+4];
        ac1 = num1 / denom; ac2 = num2 / denom; ac4 = num4 / denom;
    }
    float kurt = 0.0f;
    if (var > 0.0f) {
        float m4 = 0.0f;
        for (int i = 0; i < D; i++) { float d = xc[i]; m4 += d * d * d * d; }
        m4 /= D;
        kurt = (m4 / (var * var)) - 3.0f;
    }
    int outliers = 0;
    float threshold = 2.0f * std;
    for (int i = 0; i < D; i++) if (fabsf(xc[i]) > threshold) outliers++;
    float outlier_frac = outliers / 64.0f;
    feat[0] = mean; feat[1] = std; feat[2] = xmin; feat[3] = xmax;
    feat[4] = mean_abs_diff; feat[5] = std_diff; feat[6] = max_abs_diff;
    feat[7] = mean_abs_diff2; feat[8] = std_diff2; feat[9] = max_abs_diff2;
    feat[10] = zero_cross_rate;
    feat[11] = ac1; feat[12] = ac2; feat[13] = ac4;
    feat[14] = kurt; feat[15] = outlier_frac;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_feat = hd[2], C = hd[3];
    if (d != D || n_feat != N_FEAT || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (N_FEAT + N_FEAT + N_FEAT * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    float *feat_mean = (float *)(hd + 4);
    float *feat_std = feat_mean + N_FEAT;
    float *W = feat_std + N_FEAT;
    float *b = W + N_FEAT * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[N_FEAT], norm_feat[N_FEAT], scores[2];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < N_FEAT; j++) norm_feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        for (int c = 0; c < C; c++) {
            scores[c] = b[c];
            for (int j = 0; j < N_FEAT; j++) scores[c] += norm_feat[j] * W[j * C + c];
        }
        best = 0; if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```