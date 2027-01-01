```hypothesis
Family: label-sinfeat (sinusoid feature + linear). Computes 20 hand-crafted features per 64-sample window (mean, variance, autocorrelations, difference stats, half-window comparisons, zero-crossings, peak counts, tail means) that capture the sinusoidal structure and anomaly signatures (spike, level shift, frequency change). A logistic regression on these features should exceed label-linear accuracy because it explicitly models temporal dependencies that per-byte linear models miss, while remaining extremely fast at inference (only 20 features vs 64 bytes). If dev accuracy does not improve over label-linear (≤0.97), the feature set is insufficient.
```
```python
"""label-sinfeat: feature-based linear model for anomaly detection on quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (20): mean, std, min, max, range, mean diff, std diff, mean abs diff, mean diff2, std diff2,
autocorr lag1-4, zero-crossing rate, peak count, top5 mean, bottom5 mean, half-mean diff, half-var ratio.
Exported weights: magic 0x53494E46, n_feat, H, C; float32 feat_mean[n_feat], feat_std[n_feat], W[n_feat*C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53494E46  # 'SINF'
N_FEAT = 20
H = 0  # linear only


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(x):  # x: (64,) uint8 -> (20,) float64
    x = x.astype(np.float64)
    n = len(x)
    mu = x.mean()
    sd = x.std()
    xc = x - mu
    var = np.sum(xc * xc) + 1e-12

    feats = np.empty(N_FEAT, dtype=np.float64)
    feats[0] = mu
    feats[1] = sd
    feats[2] = x.min()
    feats[3] = x.max()
    feats[4] = feats[3] - feats[2]

    diff = x[1:] - x[:-1]
    feats[5] = diff.mean()
    feats[6] = diff.std()
    feats[7] = np.abs(diff).mean()

    diff2 = diff[1:] - diff[:-1]
    feats[8] = diff2.mean()
    feats[9] = diff2.std()

    # autocorrelations
    for lag in range(1, 5):
        feats[9 + lag] = np.sum(xc[:-lag] * xc[lag:]) / var

    # zero-crossing rate
    zc = np.sum(xc[:-1] * xc[1:] < 0)
    feats[14] = zc / (n - 1)

    # peak count
    peaks = np.sum((xc[1:-1] > xc[:-2]) & (xc[1:-1] > xc[2:]))
    feats[15] = peaks

    # top/bottom 5 means
    sorted_x = np.sort(x)
    feats[16] = sorted_x[-5:].mean()
    feats[17] = sorted_x[:5].mean()

    # half-window stats
    half = n // 2
    feats[18] = x[:half].mean() - x[half:].mean()
    var1 = x[:half].var()
    var2 = x[half:].var() + 1e-12
    feats[19] = var1 / var2

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # compute features
    X_feat = np.zeros((n, N_FEAT), dtype=np.float64)
    for i in range(n):
        X_feat[i] = compute_features(X_bytes[i])

    # normalize features
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = ((X_feat - feat_mean) / feat_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # linear model
    W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [W, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + bias
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, N_FEAT, H, C)
    out += feat_mean.astype(np.float32).tobytes()
    out += feat_std.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += bias.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-sinfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class index). */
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

/* compute 20 features from 64 uint8 samples into float array (raw, unnormalized) */
static void compute_features(const unsigned char *x, double *feat) {
    double xd[64];
    for (int i = 0; i < 64; i++) xd[i] = (double)x[i];
    double mu = 0.0;
    for (int i = 0; i < 64; i++) mu += xd[i];
    mu /= 64.0;
    double sd = 0.0;
    for (int i = 0; i < 64; i++) { double d = xd[i] - mu; sd += d * d; }
    sd = sqrt(sd / 64.0);
    double xc[64];
    for (int i = 0; i < 64; i++) xc[i] = xd[i] - mu;
    double var = 0.0;
    for (int i = 0; i < 64; i++) var += xc[i] * xc[i];
    var += 1e-12;

    feat[0] = mu;
    feat[1] = sd;
    double minv = xd[0], maxv = xd[0];
    for (int i = 1; i < 64; i++) { if (xd[i] < minv) minv = xd[i]; if (xd[i] > maxv) maxv = xd[i]; }
    feat[2] = minv;
    feat[3] = maxv;
    feat[4] = maxv - minv;

    double diff[63];
    for (int i = 0; i < 63; i++) diff[i] = xd[i+1] - xd[i];
    double sum_diff = 0.0, sum_diff2 = 0.0, sum_abs_diff = 0.0;
    for (int i = 0; i < 63; i++) { sum_diff += diff[i]; sum_diff2 += diff[i]*diff[i]; sum_abs_diff += fabs(diff[i]); }
    feat[5] = sum_diff / 63.0;
    feat[6] = sqrt(sum_diff2 / 63.0 - feat[5]*feat[5]);
    feat[7] = sum_abs_diff / 63.0;

    double diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff[i+1] - diff[i];
    double sum_diff2_ = 0.0, sum_diff2_2 = 0.0;
    for (int i = 0; i < 62; i++) { sum_diff2_ += diff2[i]; sum_diff2_2 += diff2[i]*diff2[i]; }
    feat[8] = sum_diff2_ / 62.0;
    feat[9] = sqrt(sum_diff2_2 / 62.0 - feat[8]*feat[8]);

    for (int lag = 1; lag <= 4; lag++) {
        double sum = 0.0;
        for (int i = 0; i < 64 - lag; i++) sum += xc[i] * xc[i+lag];
        feat[9 + lag] = sum / var;
    }

    int zc = 0;
    for (int i = 0; i < 63; i++) if (xc[i] * xc[i+1] < 0) zc++;
    feat[14] = (double)zc / 63.0;

    int peaks = 0;
    for (int i = 1; i < 63; i++) if (xc[i] > xc[i-1] && xc[i] > xc[i+1]) peaks++;
    feat[15] = (double)peaks;

    /* top5 and bottom5 means: sort copy */
    double sorted[64];
    memcpy(sorted, xd, 64 * sizeof(double));
    for (int i = 0; i < 63; i++) {
        for (int j = i+1; j < 64; j++) {
            if (sorted[j] < sorted[i]) { double tmp = sorted[i]; sorted[i] = sorted[j]; sorted[j] = tmp; }
        }
    }
    double top5 = 0.0, bot5 = 0.0;
    for (int i = 0; i < 5; i++) bot5 += sorted[i];
    for (int i = 59; i < 64; i++) top5 += sorted[i];
    feat[16] = top5 / 5.0;
    feat[17] = bot5 / 5.0;

    double sum_first = 0.0, sum_second = 0.0;
    for (int i = 0; i < 32; i++) sum_first += xd[i];
    for (int i = 32; i < 64; i++) sum_second += xd[i];
    double mean_first = sum_first / 32.0;
    double mean_second = sum_second / 32.0;
    feat[18] = mean_first - mean_second;

    double var_first = 0.0, var_second = 0.0;
    for (int i = 0; i < 32; i++) { double d = xd[i] - mean_first; var_first += d*d; }
    for (int i = 32; i < 64; i++) { double d = xd[i] - mean_second; var_second += d*d; }
    var_first /= 32.0; var_second /= 32.0;
    feat[19] = var_first / (var_second + 1e-12);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53494E46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 20 || H != 0 || C != 2) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 16 + 4L * (n_feat * 2 + n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + n_feat;
    const float *W         = feat_std + n_feat;
    const float *bias      = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat_raw[20];
    float feat_norm[20];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat_raw);
        for (int f = 0; f < 20; f++) {
            feat_norm[f] = (float)((feat_raw[f] - feat_mean[f]) / feat_std[f]);
        }
        scores[0] = bias[0]; scores[1] = bias[1];
        for (int f = 0; f < 20; f++) {
            scores[0] += feat_norm[f] * W[f * 2 + 0];
            scores[1] += feat_norm[f] * W[f * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```