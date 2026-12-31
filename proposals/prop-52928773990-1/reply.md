```hypothesis
Family: anomaly-feat (hand-crafted features + logistic regression).
Why: The anomalies are spikes, level shifts, and frequency changes in a noisy sinusoid. A small set of time-domain features (mean, std, differences, autocorrelations, zero-crossings, half-window statistics) captures these signatures better than raw-byte linear models. Logistic regression on 16 features is extremely fast at inference.
Failure signal: Dev accuracy ≤ label-linear (0.9695) or instructions/item > 10k.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def byte_to_float(b):
    # inverse of (x+4)/8*255 rounded and clipped to 0..255
    return (b.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(X_f32):
    # X_f32: (n, 64)
    n = X_f32.shape[0]
    feats = np.zeros((n, 16), dtype=np.float32)
    x = X_f32
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # 2: range
    feats[:, 2] = x.max(axis=1) - x.min(axis=1)
    # first differences
    diff = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 3: mean diff
    feats[:, 3] = diff.mean(axis=1)
    # 4: std diff
    feats[:, 4] = diff.std(axis=1)
    # 5: max abs diff
    feats[:, 5] = np.abs(diff).max(axis=1)
    # second differences
    diff2 = diff[:, 1:] - diff[:, :-1]  # (n, 62)
    # 6: mean diff2
    feats[:, 6] = diff2.mean(axis=1)
    # 7: std diff2
    feats[:, 7] = diff2.std(axis=1)
    # 8: max abs diff2
    feats[:, 8] = np.abs(diff2).max(axis=1)
    # 9: autocorr lag 1
    x_lag1 = x[:, :-1]
    x_lag1_n = x[:, 1:]
    num = (x_lag1 * x_lag1_n).sum(axis=1)
    den = np.sqrt((x_lag1 * x_lag1).sum(axis=1) * (x_lag1_n * x_lag1_n).sum(axis=1))
    feats[:, 9] = num / (den + 1e-8)
    # 10: autocorr lag 2
    x_lag2 = x[:, :-2]
    x_lag2_n = x[:, 2:]
    num = (x_lag2 * x_lag2_n).sum(axis=1)
    den = np.sqrt((x_lag2 * x_lag2).sum(axis=1) * (x_lag2_n * x_lag2_n).sum(axis=1))
    feats[:, 10] = num / (den + 1e-8)
    # 11: zero-crossing rate of demeaned signal
    x_demean = x - x.mean(axis=1, keepdims=True)
    signs = np.sign(x_demean)
    zc = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1)
    feats[:, 11] = zc / 63.0
    # 12: high-frequency power ratio (sum diff^2 / sum x^2)
    feats[:, 12] = (diff * diff).sum(axis=1) / (x * x).sum(axis=1).clip(min=1e-8)
    # 13: half-window mean difference (first 32 vs last 32)
    feats[:, 13] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    # 14: half-window std difference
    feats[:, 14] = x[:, :32].std(axis=1) - x[:, 32:].std(axis=1)
    # 15: max absolute deviation from median
    med = np.median(x, axis=1)
    feats[:, 15] = np.abs(x - med[:, None]).max(axis=1)
    return feats

def train_logreg(Z, y, rng, l2, lr, batch, epochs):
    n, d = Z.shape
    C = 2
    W = rng.uniform(-1, 1, (d, C)).astype(np.float32) * math.sqrt(2.0 / d)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            grad_W = z.T @ grad + l2 * W
            grad_b = grad.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # split last 20% for validation
    val_size = n // 5
    train_size = n - val_size
    # convert to float
    X_f32 = byte_to_float(X_bytes)
    # compute features
    feats = compute_features(X_f32)
    # standardize on training portion
    mean = feats[:train_size].mean(axis=0)
    std = feats[:train_size].std(axis=0)
    std[std == 0] = 1.0
    feats_norm = (feats - mean) / std
    # hyperparameter search on validation
    best_acc = -1
    best_l2 = L2
    for l2_candidate in [1e-5, 1e-4, 1e-3, 1e-2]:
        rng = np.random.default_rng(SEED)
        W, b = train_logreg(feats_norm[:train_size], y[:train_size], rng, l2_candidate, LR, BATCH,
                            min(MAX_EPOCHS, math.ceil(SAMPLES / train_size)))
        scores = feats_norm[train_size:] @ W + b
        preds = scores.argmax(axis=1)
        acc = (preds == y[train_size:]).mean()
        if acc > best_acc:
            best_acc = acc
            best_l2 = l2_candidate
    # retrain on all data with best l2
    mean_all = feats.mean(axis=0)
    std_all = feats.std(axis=0)
    std_all[std_all == 0] = 1.0
    feats_all_norm = (feats - mean_all) / std_all
    rng = np.random.default_rng(SEED)
    W, b = train_logreg(feats_all_norm, y, rng, best_l2, LR, BATCH,
                        min(MAX_EPOCHS, math.ceil(SAMPLES / n)))
    # write weights.bin
    # magic 0x414E4F4D ("ANOM"), d=16, C=2, then mean[16], std[16], W[16,2], b[2]
    out = struct.pack("<4i", 0x414E4F4D, 16, 2, 0)  # last int unused placeholder
    out += mean_all.astype("<f4").tobytes()
    out += std_all.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 4*4 + 16*4*2 + 16*4*2 + 2*4 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + (long)d*4*2 + (long)d*C*4 + C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W = std + d;
    const float *b = W + (long)d * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64];
    float feats[16];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert bytes to float
        for (int j = 0; j < 64; j++) {
            xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }
        // compute features
        float sum = 0, sum2 = 0, minv = 1e9, maxv = -1e9;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v*v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean_x = sum / 64.0f;
        float std_x = sqrtf(fmaxf(0, sum2/64.0f - mean_x*mean_x));
        feats[0] = mean_x;
        feats[1] = std_x;
        feats[2] = maxv - minv;
        // first differences
        float diff_sum = 0, diff_sum2 = 0, max_abs_diff = 0;
        for (int j = 0; j < 63; j++) {
            float d = xf[j+1] - xf[j];
            diff_sum += d; diff_sum2 += d*d;
            float ad = fabsf(d);
            if (ad > max_abs_diff) max_abs_diff = ad;
        }
        float mean_diff = diff_sum / 63.0f;
        float std_diff = sqrtf(fmaxf(0, diff_sum2/63.0f - mean_diff*mean_diff));
        feats[3] = mean_diff;
        feats[4] = std_diff;
        feats[5] = max_abs_diff;
        // second differences
        float diff2_sum = 0, diff2_sum2 = 0, max_abs_diff2 = 0;
        for (int j = 0; j < 62; j++) {
            float d1 = xf[j+1] - xf[j];
            float d2 = xf[j+2] - xf[j+1];
            float dd = d2 - d1;
            diff2_sum += dd; diff2_sum2 += dd*dd;
            float ad = fabsf(dd);
            if (ad > max_abs_diff2) max_abs_diff2 = ad;
        }
        float mean_diff2 = diff2_sum / 62.0f;
        float std_diff2 = sqrtf(fmaxf(0, diff2_sum2/62.0f - mean_diff2*mean_diff2));
        feats[6] = mean_diff2;
        feats[7] = std_diff2;
        feats[8] = max_abs_diff2;
        // autocorr lag 1
        float num1 = 0, den1_a = 0, den1_b = 0;
        for (int j = 0; j < 63; j++) {
            num1 += xf[j] * xf[j+1];
            den1_a += xf[j] * xf[j];
            den1_b += xf[j+1] * xf[j+1];
        }
        feats[9] = num1 / (sqrtf(den1_a * den1_b) + 1e-8f);
        // autocorr lag 2
        float num2 = 0, den2_a = 0, den2_b = 0;
        for (int j = 0; j < 62; j++) {
            num2 += xf[j] * xf[j+2];
            den2_a += xf[j] * xf[j];
            den2_b += xf[j+2] * xf[j+2];
        }
        feats[10] = num2 / (sqrtf(den2_a * den2_b) + 1e-8f);
        // zero-crossing rate
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            float s1 = xf[j] - mean_x;
            float s2 = xf[j+1] - mean_x;
            if ((s1 > 0 && s2 < 0) || (s1 < 0 && s2 > 0)) zc++;
        }
        feats[11] = zc / 63.0f;
        // high-frequency power ratio
        float hf_num = 0, hf_den = 0;
        for (int j = 0; j < 64; j++) hf_den += xf[j]*xf[j];
        for (int j = 0; j < 63; j++) {
            float d = xf[j+1] - xf[j];
            hf_num += d*d;
        }
        feats[12] = hf_num / (hf_den + 1e-8f);
        // half-window stats
        float sum_first = 0, sum2_first = 0, sum_last = 0, sum2_last = 0;
        for (int j = 0; j < 32; j++) {
            sum_first += xf[j]; sum2_first += xf[j]*xf[j];
        }
        for (int j = 32; j < 64; j++) {
            sum_last += xf[j]; sum2_last += xf[j]*xf[j];
        }
        float mean_first = sum_first / 32.0f;
        float mean_last = sum_last / 32.0f;
        float std_first = sqrtf(fmaxf(0, sum2_first/32.0f - mean_first*mean_first));
        float std_last = sqrtf(fmaxf(0, sum2_last/32.0f - mean_last*mean_last));
        feats[13] = mean_first - mean_last;
        feats[14] = std_first - std_last;
        // max abs deviation from median
        float sorted[64];
        memcpy(sorted, xf, 64*sizeof(float));
        for (int a = 0; a < 64; a++) {
            for (int b = a+1; b < 64; b++) {
                if (sorted[b] < sorted[a]) { float t=sorted[a]; sorted[a]=sorted[b]; sorted[b]=t; }
            }
        }
        float median = (sorted[31] + sorted[32]) * 0.5f;
        float max_dev = 0;
        for (int j = 0; j < 64; j++) {
            float dev = fabsf(xf[j] - median);
            if (dev > max_dev) max_dev = dev;
        }
        feats[15] = max_dev;
        // normalize
        for (int j = 0; j < 16; j++) {
            feats[j] = (feats[j] - mean[j]) / std[j];
        }
        // linear scores
        float scores[2] = {b[0], b[1]};
        for (int j = 0; j < 16; j++) {
            scores[0] += feats[j] * W[j*2 + 0];
            scores[1] += feats[j] * W[j*2 + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```