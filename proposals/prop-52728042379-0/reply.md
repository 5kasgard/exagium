```hypothesis
Family: label-statlogistic. Uses 8 handcrafted statistical features (mean, std, range, max abs diff, mean abs diff, zero-crossing rate, lag-1 autocorrelation, linear slope) per 64-byte window, followed by binary logistic regression. Anomalies (spike, level shift, frequency change) manifest strongly in these global statistics, so a tiny model should outperform per-byte linear while being faster (8 features vs 64). Failure: dev accuracy ≤ label-linear.
```

```python
import json, struct, sys, math
import numpy as np

SEED = 1
LR = 0.1
L2 = 1e-4
EPOCHS = 1000
BATCH = 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def compute_features(window):
    x = window.astype(np.float64)
    n = len(x)
    mean = x.mean()
    std = x.std(ddof=0)
    rng = x.max() - x.min()
    diff = np.diff(x)
    max_abs_diff = np.abs(diff).max()
    mean_abs_diff = np.abs(diff).mean()
    centered = x - mean
    zero_cross = ((centered[:-1] * centered[1:]) < 0).sum()
    zero_cross_rate = zero_cross / (n - 1)
    # population lag-1 autocorrelation
    autocorr_num = np.sum(centered[:-1] * centered[1:])
    autocorr_den = np.sum(centered[:-1] ** 2)
    autocorr = autocorr_num / autocorr_den if autocorr_den > 0 else 0.0
    # population linear regression slope
    t = np.arange(n, dtype=np.float64)
    sum_t = t.sum()
    sum_x = x.sum()
    sum_tx = np.sum(t * x)
    sum_t2 = np.sum(t * t)
    slope = (n * sum_tx - sum_t * sum_x) / (n * sum_t2 - sum_t * sum_t)
    return np.array([mean, std, rng, max_abs_diff, mean_abs_diff, zero_cross_rate, autocorr, slope], dtype=np.float64)

def main():
    card = json.load(open(sys.argv[1]))
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    X_bytes = np.array([list(rec) for rec in train_in], dtype=np.uint8)
    y = np.array([r[0] for r in train_key], dtype=np.int64)
    n = X_bytes.shape[0]
    F = np.zeros((n, 8), dtype=np.float64)
    for i in range(n):
        F[i] = compute_features(X_bytes[i])
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0, ddof=0)
    f_std[f_std == 0] = 1.0
    Z = (F - f_mean) / f_std
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, size=8).astype(np.float64)
    b = 0.0
    for epoch in range(EPOCHS):
        idx = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s+BATCH]
            Z_batch = Z[batch_idx]
            y_batch = y[batch_idx]
            logits = Z_batch @ W + b
            probs = 1.0 / (1.0 + np.exp(-logits))
            grad = probs - y_batch
            grad_W = (Z_batch.T @ grad) / len(batch_idx) + L2 * W
            grad_b = grad.mean()
            W -= LR * grad_W
            b -= LR * grad_b
    magic = 0x53544C47  # "STLG"
    feat_dim = 8
    out = struct.pack("<ii", magic, feat_dim)
    out += f_mean.astype(np.float32).tobytes()
    out += f_std.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += np.array([b], dtype=np.float32).tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    uint32_t feat_dim = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    if (magic != 0x53544C47 || feat_dim != 8) { fprintf(stderr, "bad weights magic or dim\n"); return 3; }
    if (nw != 108) { fprintf(stderr, "bad weights size %ld\n", nw); return 3; }
    float *f_mean = (float*)(wb + 8);
    float *f_std = f_mean + 8;
    float *W = f_std + 8;
    float *b = W + 8;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xi[j];
        float mean = sum / 64.0f;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = xi[j] - mean;
            var += d * d;
        }
        float std = sqrtf(var / 64.0f);
        float min = 255, max = 0;
        for (int j = 0; j < 64; j++) {
            if (xi[j] < min) min = xi[j];
            if (xi[j] > max) max = xi[j];
        }
        float range = max - min;
        float max_abs_diff = 0.0f;
        float sum_abs_diff = 0.0f;
        int zero_cross = 0;
        float autocorr_num = 0.0f, autocorr_den = 0.0f;
        float sum_t = 0.0f, sum_tx = 0.0f, sum_t2 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float t = (float)j;
            sum_t += t;
            sum_tx += t * xi[j];
            sum_t2 += t * t;
        }
        for (int j = 1; j < 64; j++) {
            float diff = xi[j] - xi[j-1];
            float abs_diff = fabsf(diff);
            if (abs_diff > max_abs_diff) max_abs_diff = abs_diff;
            sum_abs_diff += abs_diff;
            float prev_centered = xi[j-1] - mean;
            float curr_centered = xi[j] - mean;
            if (prev_centered * curr_centered < 0) zero_cross++;
            autocorr_num += prev_centered * curr_centered;
            autocorr_den += prev_centered * prev_centered;
        }
        float mean_abs_diff = sum_abs_diff / 63.0f;
        float zero_cross_rate = zero_cross / 63.0f;
        float autocorr = (autocorr_den > 0) ? autocorr_num / autocorr_den : 0.0f;
        float slope = (64.0f * sum_tx - sum_t * sum) / (64.0f * sum_t2 - sum_t * sum_t);

        float feats[8] = {mean, std, range, max_abs_diff, mean_abs_diff, zero_cross_rate, autocorr, slope};
        for (int f = 0; f < 8; f++) {
            feats[f] = (feats[f] - f_mean[f]) / f_std[f];
        }
        float logit = b[0];
        for (int f = 0; f < 8; f++) {
            logit += feats[f] * W[f];
        }
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```