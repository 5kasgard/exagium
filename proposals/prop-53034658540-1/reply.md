```hypothesis
Family: label-feat-linear. Compute 25 handcrafted features (statistics, differences, autocorrelations, DFT magnitudes) from each 64-byte window, z-score them, and train a linear classifier. The features capture spike, level-shift, and frequency-change anomalies better than raw bytes. If dev accuracy does not exceed label-linear, the feature set is insufficient.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def compute_features(x):  # x: (n, 64) uint8
    n = x.shape[0]
    xf = x.astype(np.float64)
    feats = np.zeros((n, 25), dtype=np.float64)
    feats[:, 0] = xf.mean(axis=1)
    feats[:, 1] = xf.std(axis=1)
    feats[:, 2] = xf.max(axis=1)
    feats[:, 3] = xf.min(axis=1)
    diff1 = xf[:, 1:] - xf[:, :-1]
    feats[:, 4] = diff1.mean(axis=1)
    feats[:, 5] = diff1.std(axis=1)
    feats[:, 6] = diff1.max(axis=1)
    feats[:, 7] = diff1.min(axis=1)
    feats[:, 8] = np.abs(diff1).mean(axis=1)
    diff2 = xf[:, 2:] - 2 * xf[:, 1:-1] + xf[:, :-2]
    feats[:, 9] = diff2.mean(axis=1)
    feats[:, 10] = diff2.std(axis=1)
    feats[:, 11] = np.abs(diff2).max(axis=1)
    xc = xf - feats[:, 0:1]
    var = (xc ** 2).sum(axis=1)
    ac1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / (var + 1e-12)
    feats[:, 12] = ac1
    ac2 = (xc[:, :-2] * xc[:, 2:]).sum(axis=1) / (var + 1e-12)
    feats[:, 13] = ac2
    zc = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1) / 63.0
    feats[:, 14] = zc
    feats[:, 15] = np.abs(xf).mean(axis=1)
    feats[:, 16] = (xf ** 2).mean(axis=1)
    N = 64
    k_vals = np.arange(1, 9)
    n_arr = np.arange(N)
    cos_table = np.cos(2 * np.pi * k_vals[:, None] * n_arr[None, :] / N)
    sin_table = np.sin(2 * np.pi * k_vals[:, None] * n_arr[None, :] / N)
    real_parts = xf @ cos_table.T
    imag_parts = -xf @ sin_table.T
    mag = np.sqrt(real_parts ** 2 + imag_parts ** 2)
    feats[:, 17:25] = mag
    return feats


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    n = X_bytes.shape[0]

    feats = compute_features(X_bytes)
    F = feats.shape[1]

    feat_mean = feats.mean(axis=0).astype(np.float32)
    feat_std = feats.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((feats - feat_mean) / feat_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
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
            scores = z @ W + b
            g = softmax_grad(scores, yy)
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

    out = struct.pack("<4i", 0x46454C31, 64, F, C)
    out += feat_mean.tobytes()
    out += feat_std.tobytes()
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

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

static void compute_features(const unsigned char *x, float *feats) {
    double xd[64];
    for (int i = 0; i < 64; i++) xd[i] = (double)x[i];

    double sum = 0.0;
    for (int i = 0; i < 64; i++) sum += xd[i];
    double mean = sum / 64.0;
    feats[0] = (float)mean;

    double var = 0.0;
    for (int i = 0; i < 64; i++) {
        double d = xd[i] - mean;
        var += d * d;
    }
    var /= 64.0;
    double std = sqrt(var);
    feats[1] = (float)std;

    double maxv = xd[0], minv = xd[0];
    for (int i = 1; i < 64; i++) {
        if (xd[i] > maxv) maxv = xd[i];
        if (xd[i] < minv) minv = xd[i];
    }
    feats[2] = (float)maxv;
    feats[3] = (float)minv;

    double diff1[63];
    double sum_diff1 = 0.0, sum_diff1_sq = 0.0;
    double max_diff1 = 0.0, min_diff1 = 0.0;
    double sum_abs_diff1 = 0.0;
    for (int i = 0; i < 63; i++) {
        diff1[i] = xd[i+1] - xd[i];
        sum_diff1 += diff1[i];
        sum_diff1_sq += diff1[i] * diff1[i];
        if (i == 0 || diff1[i] > max_diff1) max_diff1 = diff1[i];
        if (i == 0 || diff1[i] < min_diff1) min_diff1 = diff1[i];
        sum_abs_diff1 += fabs(diff1[i]);
    }
    feats[4] = (float)(sum_diff1 / 63.0);
    double mean_diff1 = sum_diff1 / 63.0;
    double var_diff1 = sum_diff1_sq / 63.0 - mean_diff1 * mean_diff1;
    if (var_diff1 < 0) var_diff1 = 0;
    feats[5] = (float)sqrt(var_diff1);
    feats[6] = (float)max_diff1;
    feats[7] = (float)min_diff1;
    feats[8] = (float)(sum_abs_diff1 / 63.0);

    double diff2[62];
    double sum_diff2 = 0.0, sum_diff2_sq = 0.0;
    double max_abs_diff2 = 0.0;
    for (int i = 0; i < 62; i++) {
        diff2[i] = xd[i+2] - 2.0 * xd[i+1] + xd[i];
        sum_diff2 += diff2[i];
        sum_diff2_sq += diff2[i] * diff2[i];
        double ad = fabs(diff2[i]);
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
    }
    feats[9] = (float)(sum_diff2 / 62.0);
    double mean_diff2 = sum_diff2 / 62.0;
    double var_diff2 = sum_diff2_sq / 62.0 - mean_diff2 * mean_diff2;
    if (var_diff2 < 0) var_diff2 = 0;
    feats[10] = (float)sqrt(var_diff2);
    feats[11] = (float)max_abs_diff2;

    double xc[64];
    double var_x = 0.0;
    for (int i = 0; i < 64; i++) {
        xc[i] = xd[i] - mean;
        var_x += xc[i] * xc[i];
    }
    double ac1_num = 0.0, ac2_num = 0.0;
    for (int i = 0; i < 63; i++) ac1_num += xc[i] * xc[i+1];
    for (int i = 0; i < 62; i++) ac2_num += xc[i] * xc[i+2];
    feats[12] = (float)(ac1_num / (var_x + 1e-12));
    feats[13] = (float)(ac2_num / (var_x + 1e-12));

    int zc = 0;
    for (int i = 0; i < 63; i++) {
        if (xc[i] * xc[i+1] < 0) zc++;
    }
    feats[14] = (float)zc / 63.0;

    double sum_abs = 0.0;
    for (int i = 0; i < 64; i++) sum_abs += fabs(xd[i]);
    feats[15] = (float)(sum_abs / 64.0);

    double energy = 0.0;
    for (int i = 0; i < 64; i++) energy += xd[i] * xd[i];
    feats[16] = (float)(energy / 64.0);

    for (int k = 1; k <= 8; k++) {
        double real = 0.0, imag = 0.0;
        for (int n = 0; n < 64; n++) {
            double angle = 2.0 * M_PI * k * n / 64.0;
            real += xd[n] * cos(angle);
            imag -= xd[n] * sin(angle);
        }
        double mag = sqrt(real*real + imag*imag);
        feats[16 + k] = (float)mag;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 25 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * F * 2 + 4L * F * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[25];
    float norm_feats[25];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(xi, feats);
        for (int j = 0; j < F; j++) {
            norm_feats[j] = (feats[j] - feat_mean[j]) / feat_std[j];
        }
        for (int c = 0; c < C; c++) {
            double sum = b[c];
            for (int j = 0; j < F; j++) {
                sum += norm_feats[j] * W[j * C + c];
            }
            scores[c] = (float)sum;
        }
        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```