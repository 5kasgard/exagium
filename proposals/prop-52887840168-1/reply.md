```hypothesis
Family: label-statlog. Computes 13 statistical features (mean, std, min, max, first/second difference stats, autocorrelations, zero-crossing rate, half-window mean diff, range) from each 64-byte window, standardizes them, and trains a multinomial logistic regression with Adam. This directly targets the three anomaly types (spike, level shift, frequency change) with interpretable features, yielding higher accuracy than per-byte linear models at very low inference cost (~13 features). If dev accuracy does not beat label-linear, it indicates the anomalies require more complex temporal interactions than these handcrafted statistics capture.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5354414C  # "STAL"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, d) uint8
    n, d = X.shape
    Xf = X.astype(np.float32)
    feats = np.zeros((n, 13), dtype=np.float32)
    # 0: mean
    feats[:, 0] = Xf.mean(axis=1)
    # 1: std
    feats[:, 1] = Xf.std(axis=1)
    # 2: min
    feats[:, 2] = Xf.min(axis=1)
    # 3: max
    feats[:, 3] = Xf.max(axis=1)
    # first differences
    diff1 = Xf[:, 1:] - Xf[:, :-1]
    # 4: mean of first differences
    feats[:, 4] = diff1.mean(axis=1)
    # 5: std of first differences
    feats[:, 5] = diff1.std(axis=1)
    # 6: max absolute first difference
    feats[:, 6] = np.abs(diff1).max(axis=1)
    # second differences
    diff2 = Xf[:, 2:] - 2 * Xf[:, 1:-1] + Xf[:, :-2]
    # 7: mean of second differences
    feats[:, 7] = diff2.mean(axis=1)
    # 8: std of second differences
    feats[:, 8] = diff2.std(axis=1)
    # 9: max absolute second difference
    feats[:, 9] = np.abs(diff2).max(axis=1)
    # 10: autocorrelation at lag 1
    xc = Xf - feats[:, 0:1]
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1) + 1e-8
    feats[:, 10] = num / den
    # 11: autocorrelation at lag 2
    num2 = (xc[:, :-2] * xc[:, 2:]).sum(axis=1)
    feats[:, 11] = num2 / den
    # 12: zero-crossing rate of first differences
    sign_changes = ((diff1[:, :-1] * diff1[:, 1:]) < 0).sum(axis=1)
    feats[:, 12] = sign_changes.astype(np.float32) / (d - 2)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # compute features
    F = compute_features(X)  # (n, 13)
    f = F.shape[1]

    # standardize features on training set
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (F - f_mean) / f_std  # (n, f)

    rng = np.random.default_rng(SEED)
    # logistic regression weights: (f, C)
    W = (rng.uniform(-1, 1, (f, C)) * math.sqrt(6.0 / f)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, f, C, f_mean[f], f_std[f], W[f*C], b[C]
    out = struct.pack("<4i", MAGIC, d, f, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x5354414C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], f = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16L + 4L * f * 2 + 4L * f * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *f_mean = (const float *)(hd + 4);
    const float *f_std = f_mean + f;
    const float *W = f_std + f;
    const float *b = W + (long)f * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * f);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* compute features */
        float sum = 0.0f, sum2 = 0.0f;
        float minv = 255.0f, maxv = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / d;
        float std = sqrtf(sum2 / d - mean * mean);
        if (std < 1e-6f) std = 1.0f;
        feat[0] = mean;
        feat[1] = std;
        feat[2] = minv;
        feat[3] = maxv;
        /* first differences */
        float diff1_sum = 0.0f, diff1_sum2 = 0.0f, diff1_maxabs = 0.0f;
        float prev_diff = 0.0f;
        int sign_changes = 0;
        for (int j = 1; j < d; j++) {
            float diff = xi[j] - xi[j-1];
            diff1_sum += diff;
            diff1_sum2 += diff * diff;
            float ad = fabsf(diff);
            if (ad > diff1_maxabs) diff1_maxabs = ad;
            if (j > 1 && prev_diff * diff < 0.0f) sign_changes++;
            prev_diff = diff;
        }
        float diff1_mean = diff1_sum / (d - 1);
        float diff1_std = sqrtf(diff1_sum2 / (d - 1) - diff1_mean * diff1_mean);
        feat[4] = diff1_mean;
        feat[5] = diff1_std;
        feat[6] = diff1_maxabs;
        /* second differences */
        float diff2_sum = 0.0f, diff2_sum2 = 0.0f, diff2_maxabs = 0.0f;
        for (int j = 2; j < d; j++) {
            float diff2 = xi[j] - 2.0f * xi[j-1] + xi[j-2];
            diff2_sum += diff2;
            diff2_sum2 += diff2 * diff2;
            float ad = fabsf(diff2);
            if (ad > diff2_maxabs) diff2_maxabs = ad;
        }
        float diff2_mean = diff2_sum / (d - 2);
        float diff2_std = sqrtf(diff2_sum2 / (d - 2) - diff2_mean * diff2_mean);
        feat[7] = diff2_mean;
        feat[8] = diff2_std;
        feat[9] = diff2_maxabs;
        /* autocorrelation lag 1 and 2 */
        float xc_sum = 0.0f, xc2_sum = 0.0f, ac1_num = 0.0f, ac2_num = 0.0f;
        for (int j = 0; j < d; j++) {
            float xc = xi[j] - mean;
            xc_sum += xc * xc;
            if (j < d - 1) ac1_num += xc * (xi[j+1] - mean);
            if (j < d - 2) ac2_num += xc * (xi[j+2] - mean);
        }
        if (xc_sum < 1e-6f) xc_sum = 1.0f;
        feat[10] = ac1_num / xc_sum;
        feat[11] = ac2_num / xc_sum;
        /* zero-crossing rate of first differences */
        feat[12] = (float)sign_changes / (d - 2);
        /* standardize */
        for (int j = 0; j < f; j++) {
            feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        }
        /* linear scores */
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < f; j++) s += feat[j] * W[(long)j * C + c];
            scores[c] = s;
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```