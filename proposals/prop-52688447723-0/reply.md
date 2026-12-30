```hypothesis
Family: label-difffeat. Anomalies (spikes, level shifts, frequency changes) are captured by simple statistics on first/second differences, half-window means/variances, and autocorrelations. A linear classifier on these 15 handcrafted features is highly expressive for this task, trains deterministically in seconds, and runs at extremely low cost (no per-byte tables, just a few dozen FLOPs/item). If dev accuracy does not exceed label-linear, the feature set is insufficient.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 100
SAMPLES = 600000
F = 15  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = []
    # 0: mean
    mean = Xf.mean(axis=1)
    feats.append(mean)
    # 1: std
    std = Xf.std(axis=1)
    feats.append(std)
    # first differences
    diff1 = np.diff(Xf, axis=1)  # (n, 63)
    # 2: max abs diff1
    feats.append(np.max(np.abs(diff1), axis=1))
    # 3: mean abs diff1
    feats.append(np.mean(np.abs(diff1), axis=1))
    # second differences
    diff2 = np.diff(diff1, axis=1)  # (n, 62)
    # 4: max abs diff2
    feats.append(np.max(np.abs(diff2), axis=1))
    # 5: spike count above mean+2*std
    feats.append(np.sum(Xf > mean[:, None] + 2 * std[:, None], axis=1))
    # 6: spike count below mean-2*std
    feats.append(np.sum(Xf < mean[:, None] - 2 * std[:, None], axis=1))
    # 7: max
    feats.append(np.max(Xf, axis=1))
    # 8: min
    feats.append(np.min(Xf, axis=1))
    # 9: range
    feats.append(feats[7] - feats[8])
    # 10: mean first half - mean second half
    half = 32
    feats.append(Xf[:, :half].mean(axis=1) - Xf[:, half:].mean(axis=1))
    # 11: var first half - var second half
    feats.append(Xf[:, :half].var(axis=1) - Xf[:, half:].var(axis=1))
    # autocorrelations
    xc = Xf - mean[:, None]
    denom = np.sum(xc ** 2, axis=1) + 1e-8
    # 12: autocorr lag1
    feats.append(np.sum(xc[:, 1:] * xc[:, :-1], axis=1) / denom)
    # 13: autocorr lag2
    feats.append(np.sum(xc[:, 2:] * xc[:, :-2], axis=1) / denom)
    # 14: mean abs diff2
    feats.append(np.mean(np.abs(diff2), axis=1))
    return np.stack(feats, axis=1).astype(np.float32)  # (n, F)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    Fmat = compute_features(X)  # (n, F)
    f_mean = Fmat.mean(axis=0)
    f_std = Fmat.std(axis=0)
    f_std[f_std == 0] = 1.0
    Fn = (Fmat - f_mean) / f_std

    rng = np.random.default_rng(SEED)
    w = rng.normal(0, 0.01, size=F).astype(np.float32)
    b = np.float32(0.0)

    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = 0.0, 0.0
    t = 0
    max_epochs = min(EPOCHS, (SAMPLES + n - 1) // n)
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = Fn[idx]
            yb = y[idx]
            logits = Xb @ w + b
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = p - yb
            grad_w = (Xb.T @ grad) / BATCH + L2 * w
            grad_b = grad.mean()
            t += 1
            beta1, beta2 = 0.9, 0.999
            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * (grad_w * grad_w)
            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * (grad_b * grad_b)
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + 1e-8)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)

    # write weights.bin: magic, F, mean[F], std[F], w[F], b
    magic = 0x46454154  # "FEAT"
    out = struct.pack("<2i", magic, F)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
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

#define F 15
#define D 64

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

static void compute_features(const unsigned char *xi, float *feats) {
    float sum = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < D; i++) {
        float v = (float)xi[i];
        sum += v;
        sum2 += v * v;
    }
    float mean = sum / D;
    float variance = sum2 / D - mean * mean;
    float std = variance > 0.0f ? sqrtf(variance) : 0.0f;

    float diff1[D-1];
    float max_abs_diff1 = 0.0f, sum_abs_diff1 = 0.0f;
    for (int i = 0; i < D-1; i++) {
        float d = (float)xi[i+1] - (float)xi[i];
        diff1[i] = d;
        float ad = fabsf(d);
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
        sum_abs_diff1 += ad;
    }
    float mean_abs_diff1 = sum_abs_diff1 / (D-1);

    float diff2[D-2];
    float max_abs_diff2 = 0.0f, sum_abs_diff2 = 0.0f;
    for (int i = 0; i < D-2; i++) {
        float d = diff1[i+1] - diff1[i];
        diff2[i] = d;
        float ad = fabsf(d);
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
        sum_abs_diff2 += ad;
    }
    float mean_abs_diff2 = sum_abs_diff2 / (D-2);

    int spike_above = 0, spike_below = 0;
    float upper = mean + 2.0f * std;
    float lower = mean - 2.0f * std;
    for (int i = 0; i < D; i++) {
        float v = (float)xi[i];
        if (v > upper) spike_above++;
        if (v < lower) spike_below++;
    }

    float max_val = (float)xi[0], min_val = (float)xi[0];
    for (int i = 1; i < D; i++) {
        float v = (float)xi[i];
        if (v > max_val) max_val = v;
        if (v < min_val) min_val = v;
    }
    float range = max_val - min_val;

    float sum_first = 0.0f, sum2_first = 0.0f;
    float sum_second = 0.0f, sum2_second = 0.0f;
    for (int i = 0; i < D/2; i++) {
        float v = (float)xi[i];
        sum_first += v;
        sum2_first += v * v;
    }
    for (int i = D/2; i < D; i++) {
        float v = (float)xi[i];
        sum_second += v;
        sum2_second += v * v;
    }
    float mean_first = sum_first / (D/2);
    float mean_second = sum_second / (D/2);
    float var_first = sum2_first / (D/2) - mean_first * mean_first;
    float var_second = sum2_second / (D/2) - mean_second * mean_second;
    float mean_diff_half = mean_first - mean_second;
    float var_diff_half = var_first - var_second;

    float denom = 0.0f;
    float num1 = 0.0f, num2 = 0.0f;
    for (int i = 0; i < D; i++) {
        float v = (float)xi[i] - mean;
        denom += v * v;
        if (i > 0) num1 += v * ((float)xi[i-1] - mean);
        if (i > 1) num2 += v * ((float)xi[i-2] - mean);
    }
    float autocorr1 = (denom > 1e-8f) ? num1 / denom : 0.0f;
    float autocorr2 = (denom > 1e-8f) ? num2 / denom : 0.0f;

    feats[0] = mean;
    feats[1] = std;
    feats[2] = max_abs_diff1;
    feats[3] = mean_abs_diff1;
    feats[4] = max_abs_diff2;
    feats[5] = (float)spike_above;
    feats[6] = (float)spike_below;
    feats[7] = max_val;
    feats[8] = min_val;
    feats[9] = range;
    feats[10] = mean_diff_half;
    feats[11] = var_diff_half;
    feats[12] = autocorr1;
    feats[13] = autocorr2;
    feats[14] = mean_abs_diff2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 8 + 4 * (F * 3 + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x46454154 || hdr[1] != F) { fprintf(stderr, "bad weights header\n"); return 3; }
    const float *f_mean = (const float *)(hdr + 2);
    const float *f_std  = f_mean + F;
    const float *w      = f_std + F;
    const float *b      = w + F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        float feats[F];
        compute_features(xi, feats);
        for (int j = 0; j < F; j++) {
            feats[j] = (feats[j] - f_mean[j]) / f_std[j];
        }
        float score = b[0];
        for (int j = 0; j < F; j++) score += feats[j] * w[j];
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```