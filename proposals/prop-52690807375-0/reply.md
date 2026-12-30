```hypothesis
Family: statfeat (statistical/spectral features + tiny MLP). The anomaly types (spike, level shift, frequency change) on noisy sinusoids produce distinct signatures in robust statistics (median, MAD, quartiles), difference moments (spike energy), half-window contrasts (level shift), and zero-crossing/autocorrelation features (frequency change). A 20-feature vector fed to a 16-unit ReLU MLP (≈500 params) should exceed linear accuracy at ~2k instructions/item. Failure: dev accuracy ≤ label-linear (0.936) or instructions > 5k/item.
```
```python
"""statfeat: 20 hand-crafted features + 16-unit ReLU MLP for anomaly detection on quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (float32): mean, std, min, max, median, q1, q3, mad, diff1_mean, diff1_std, diff1_maxabs,
diff2_mean, diff2_std, diff2_maxabs, half_mean_diff, half_std_ratio, zcr, acf1, acf16, spike_frac.
Exported: magic 0x53544631, d=20, H=16, C=2; float32 W1[20][16], b1[16], W2[16][2], b2[2]."""
import json, math, struct, sys

import numpy as np

H, C = 16, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 20), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: min, 3: max
    f[:, 2] = x.min(axis=1)
    f[:, 3] = x.max(axis=1)
    # 4: median, 5: q1, 6: q3
    f[:, 4] = np.median(x, axis=1)
    f[:, 5] = np.percentile(x, 25, axis=1)
    f[:, 6] = np.percentile(x, 75, axis=1)
    # 7: MAD (median absolute deviation)
    med = f[:, 4:5]
    f[:, 7] = np.median(np.abs(x - med), axis=1)
    # first differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    f[:, 8] = d1.mean(axis=1)
    f[:, 9] = d1.std(axis=1)
    f[:, 10] = np.abs(d1).max(axis=1)
    # second differences
    d2 = d1[:, 1:] - d1[:, :-1]  # (n, 62)
    f[:, 11] = d2.mean(axis=1)
    f[:, 12] = d2.std(axis=1)
    f[:, 13] = np.abs(d2).max(axis=1)
    # 14: half mean diff (first 32 vs last 32)
    f[:, 14] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    # 15: half std ratio
    f[:, 15] = x[:, :32].std(axis=1) / (x[:, 32:].std(axis=1) + 1e-6)
    # 16: zero-crossing rate (on de-meaned)
    xc = x - x.mean(axis=1, keepdims=True)
    zc = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1).astype(np.float32)
    f[:, 16] = zc / 63.0
    # 17: autocorrelation lag 1, 18: lag 16
    for lag, col in [(1, 17), (16, 18)]:
        x1 = xc[:, :-lag]
        x2 = xc[:, lag:]
        num = (x1 * x2).sum(axis=1)
        den = np.sqrt((x1 * x1).sum(axis=1) * (x2 * x2).sum(axis=1) + 1e-6)
        f[:, col] = num / den
    # 19: spike fraction (|x - median| > 3 * MAD)
    mad = f[:, 7:8]
    spike = (np.abs(x - med) > 3 * mad).sum(axis=1).astype(np.float32)
    f[:, 19] = spike / 64.0
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert X.shape[1] == 64
    F = compute_features(X)
    n, d = F.shape
    assert d == 20
    rng = np.random.default_rng(SEED)
    # init
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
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
            z, yy = F[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # export
    magic = 0x53544631  # 'STF1'
    out = struct.pack("<4i", magic, d, H, C)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* statfeat: 20 features + 16-unit ReLU MLP. ./infer weights.bin in.rec N */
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

/* insertion sort for median/quartiles (64 elements) */
static void sort_f32(float *a, int n) {
    for (int i = 1; i < n; i++) {
        float key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; }
        a[j + 1] = key;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 20 || H != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (long)d * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20], hidden[16], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* convert to float */
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        /* feature 0: mean */
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        feat[0] = sum / 64.0f;
        /* feature 1: std */
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - feat[0]; var += d * d; }
        feat[1] = sqrtf(var / 64.0f);
        /* features 2,3: min, max */
        float xmin = xf[0], xmax = xf[0];
        for (int j = 1; j < 64; j++) { if (xf[j] < xmin) xmin = xf[j]; if (xf[j] > xmax) xmax = xf[j]; }
        feat[2] = xmin; feat[3] = xmax;
        /* features 4,5,6: median, q1, q3 (need sorted copy) */
        float xs[64];
        memcpy(xs, xf, 64 * sizeof(float));
        sort_f32(xs, 64);
        feat[4] = xs[31];  // median (0-indexed, 31/32 average -> use 31)
        feat[5] = xs[15];  // q1
        feat[6] = xs[47];  // q3
        /* feature 7: MAD */
        float mad_sum = 0.0f;
        for (int j = 0; j < 64; j++) { float d = fabsf(xf[j] - feat[4]); xs[j] = d; }
        sort_f32(xs, 64);
        feat[7] = xs[31];
        /* features 8,9,10: first differences */
        float d1[63], d1_sum = 0.0f, d1_sq = 0.0f, d1_maxabs = 0.0f;
        for (int j = 0; j < 63; j++) {
            d1[j] = xf[j + 1] - xf[j];
            d1_sum += d1[j];
            float ad = fabsf(d1[j]);
            if (ad > d1_maxabs) d1_maxabs = ad;
        }
        feat[8] = d1_sum / 63.0f;
        float d1_mean = feat[8];
        for (int j = 0; j < 63; j++) { float d = d1[j] - d1_mean; d1_sq += d * d; }
        feat[9] = sqrtf(d1_sq / 63.0f);
        feat[10] = d1_maxabs;
        /* features 11,12,13: second differences */
        float d2[62], d2_sum = 0.0f, d2_sq = 0.0f, d2_maxabs = 0.0f;
        for (int j = 0; j < 62; j++) {
            d2[j] = d1[j + 1] - d1[j];
            d2_sum += d2[j];
            float ad = fabsf(d2[j]);
            if (ad > d2_maxabs) d2_maxabs = ad;
        }
        feat[11] = d2_sum / 62.0f;
        float d2_mean = feat[11];
        for (int j = 0; j < 62; j++) { float d = d2[j] - d2_mean; d2_sq += d * d; }
        feat[12] = sqrtf(d2_sq / 62.0f);
        feat[13] = d2_maxabs;
        /* feature 14: half mean diff */
        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += xf[j];
        for (int j = 32; j < 64; j++) sum_second += xf[j];
        feat[14] = sum_first / 32.0f - sum_second / 32.0f;
        /* feature 15: half std ratio */
        float var_first = 0.0f, var_second = 0.0f, mean_first = sum_first / 32.0f, mean_second = sum_second / 32.0f;
        for (int j = 0; j < 32; j++) { float d = xf[j] - mean_first; var_first += d * d; }
        for (int j = 32; j < 64; j++) { float d = xf[j] - mean_second; var_second += d * d; }
        feat[15] = sqrtf(var_first / 32.0f) / (sqrtf(var_second / 32.0f) + 1e-6f);
        /* feature 16: zero-crossing rate */
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - feat[0];
        int zc = 0;
        for (int j = 0; j < 63; j++) if (xc[j] * xc[j + 1] < 0.0f) zc++;
        feat[16] = (float)zc / 63.0f;
        /* features 17,18: autocorrelation lag 1 and 16 */
        for (int li = 0; li < 2; li++) {
            int lag = (li == 0) ? 1 : 16;
            int nlag = 64 - lag;
            float num = 0.0f, den1 = 0.0f, den2 = 0.0f;
            for (int j = 0; j < nlag; j++) {
                num += xc[j] * xc[j + lag];
                den1 += xc[j] * xc[j];
                den2 += xc[j + lag] * xc[j + lag];
            }
            feat[17 + li] = num / (sqrtf(den1 * den2) + 1e-6f);
        }
        /* feature 19: spike fraction */
        int spike = 0;
        float thresh = 3.0f * feat[7];
        for (int j = 0; j < 64; j++) if (fabsf(xf[j] - feat[4]) > thresh) spike++;
        feat[19] = (float)spike / 64.0f;
        /* MLP forward: hidden = ReLU(feat @ W1 + b1) */
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < d; j++) acc += feat[j] * W1[(long)j * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        /* output logits */
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }
        /* argmax */
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```