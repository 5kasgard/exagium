```hypothesis
Family: label-tfeat (temporal features + logistic regression). Computes 16 hand-crafted temporal features per 64-sample window (statistics, differences, spectral, autocorrelation) and trains a regularized logistic regression. Anomalies (spike, level shift, frequency change) produce strong signatures in these features (e.g., max abs diff, half-window mean diff, high-frequency energy) that per-byte linear models miss. Failure: dev accuracy ≤ label-linear or inference cost > 2× label-linear.
```
```python
"""label-tfeat: temporal features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54464554  # 'TFET'
N_FEAT = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float64)
    x = X.astype(np.float64)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: min
    f[:, 2] = x.min(axis=1)
    # 3: max
    f[:, 3] = x.max(axis=1)
    # first differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    ad1 = np.abs(d1)
    # 4: max abs first diff
    f[:, 4] = ad1.max(axis=1)
    # 5: mean abs first diff
    f[:, 5] = ad1.mean(axis=1)
    # second differences
    d2 = x[:, 2:] - 2*x[:, 1:-1] + x[:, :-2]  # (n, 62)
    ad2 = np.abs(d2)
    # 6: max abs second diff
    f[:, 6] = ad2.max(axis=1)
    # 7: zero crossing rate of first diff
    sign_d1 = np.sign(d1)
    zc = (sign_d1[:, 1:] * sign_d1[:, :-1] < 0).sum(axis=1)
    f[:, 7] = zc / 62.0
    # 8: mean first half - mean second half
    f[:, 8] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    # 9: std first half - std second half
    f[:, 9] = x[:, :32].std(axis=1) - x[:, 32:].std(axis=1)
    # 10: sum sq first diff (high freq energy)
    f[:, 10] = (d1 * d1).sum(axis=1)
    # 11: sum sq second diff
    f[:, 11] = (d2 * d2).sum(axis=1)
    # 12: autocorr lag 1
    xc = x - x.mean(axis=1, keepdims=True)
    num1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1)
    f[:, 12] = num1 / (den + 1e-12)
    # 13: autocorr lag 2
    num2 = (xc[:, :-2] * xc[:, 2:]).sum(axis=1)
    f[:, 13] = num2 / (den + 1e-12)
    # 14: kurtosis (excess)
    m4 = (xc ** 4).mean(axis=1)
    v2 = (xc ** 2).mean(axis=1)
    f[:, 14] = m4 / (v2 * v2 + 1e-12) - 3.0
    # 15: skewness
    m3 = (xc ** 3).mean(axis=1)
    f[:, 15] = m3 / (v2 * np.sqrt(v2) + 1e-12)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    # compute features
    F = compute_features(X)
    # standardize on train
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (F - f_mean) / f_std  # (n, 16)
    # logistic regression (binary: weight vector for class 1, bias)
    rng = np.random.default_rng(SEED)
    w = (rng.uniform(-1, 1, N_FEAT) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.float32(0.0)
    # Adam state
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # sigmoid
            logits = z @ w + b
            p = 1.0 / (1.0 + np.exp(-logits))
            # gradient for class 1 (yy=1) vs class 0
            grad = p - yy  # (batch,)
            g_w = (z.T @ grad) / len(yy) + L2 * w
            g_b = grad.mean()
            t += 1
            # Adam update
            m_w = 0.9 * m_w + 0.1 * g_w
            v_w = 0.999 * v_w + 0.001 * g_w * g_w
            m_b = 0.9 * m_b + 0.1 * g_b
            v_b = 0.999 * v_b + 0.001 * g_b * g_b
            m_w_hat = m_w / (1 - 0.9 ** t)
            v_w_hat = v_w / (1 - 0.999 ** t)
            m_b_hat = m_b / (1 - 0.9 ** t)
            v_b_hat = v_b / (1 - 0.999 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + 1e-8)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)
    # pack weights: magic, n_feat, f_mean[16], f_std[16], w[16], b
    out = struct.pack("<2I", MAGIC, N_FEAT)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tfeat infer: ./infer weights.bin in.rec N
 * Computes 16 temporal features per 64-byte window, standardizes, logistic regression. */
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
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x54464554) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hdr[1];
    if (n_feat != 16) { fprintf(stderr, "bad n_feat %d\n", n_feat); return 3; }
    if (nw != 8 + 4 * n_feat * 4) { fprintf(stderr, "bad weights size %ld != %d\n", nw, 8 + 4 * n_feat * 4); return 3; }
    const float *f_mean = (const float *)(hdr + 2);
    const float *f_std = f_mean + n_feat;
    const float *w = f_std + n_feat;
    const float *b = w + n_feat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat[16];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert to double
        double xd[64];
        for (int j = 0; j < 64; j++) xd[j] = (double)xi[j];
        // 0: mean
        double sum = 0.0;
        for (int j = 0; j < 64; j++) sum += xd[j];
        double mean = sum / 64.0;
        feat[0] = mean;
        // 1: std
        double var = 0.0;
        for (int j = 0; j < 64; j++) { double d = xd[j] - mean; var += d * d; }
        var /= 64.0;
        double std = sqrt(var);
        feat[1] = std;
        // 2: min, 3: max
        double mn = xd[0], mx = xd[0];
        for (int j = 1; j < 64; j++) { if (xd[j] < mn) mn = xd[j]; if (xd[j] > mx) mx = xd[j]; }
        feat[2] = mn; feat[3] = mx;
        // first diff
        double d1[63], ad1[63];
        double max_ad1 = 0.0, sum_ad1 = 0.0;
        for (int j = 0; j < 63; j++) {
            d1[j] = xd[j+1] - xd[j];
            ad1[j] = fabs(d1[j]);
            if (ad1[j] > max_ad1) max_ad1 = ad1[j];
            sum_ad1 += ad1[j];
        }
        feat[4] = max_ad1;
        feat[5] = sum_ad1 / 63.0;
        // second diff
        double d2[62], ad2[62];
        double max_ad2 = 0.0;
        for (int j = 0; j < 62; j++) {
            d2[j] = xd[j+2] - 2.0*xd[j+1] + xd[j];
            ad2[j] = fabs(d2[j]);
            if (ad2[j] > max_ad2) max_ad2 = ad2[j];
        }
        feat[6] = max_ad2;
        // 7: zero crossing rate of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            double s1 = (d1[j] > 0) - (d1[j] < 0);
            double s2 = (d1[j+1] > 0) - (d1[j+1] < 0);
            if (s1 * s2 < 0) zc++;
        }
        feat[7] = zc / 62.0;
        // 8: mean first half - mean second half
        double sum_fh = 0.0, sum_sh = 0.0;
        for (int j = 0; j < 32; j++) sum_fh += xd[j];
        for (int j = 32; j < 64; j++) sum_sh += xd[j];
        feat[8] = sum_fh/32.0 - sum_sh/32.0;
        // 9: std first half - std second half
        double mean_fh = sum_fh/32.0, mean_sh = sum_sh/32.0;
        double var_fh = 0.0, var_sh = 0.0;
        for (int j = 0; j < 32; j++) { double d = xd[j] - mean_fh; var_fh += d*d; }
        for (int j = 32; j < 64; j++) { double d = xd[j] - mean_sh; var_sh += d*d; }
        feat[9] = sqrt(var_fh/32.0) - sqrt(var_sh/32.0);
        // 10: sum sq d1
        double sum_sq_d1 = 0.0;
        for (int j = 0; j < 63; j++) sum_sq_d1 += d1[j] * d1[j];
        feat[10] = sum_sq_d1;
        // 11: sum sq d2
        double sum_sq_d2 = 0.0;
        for (int j = 0; j < 62; j++) sum_sq_d2 += d2[j] * d2[j];
        feat[11] = sum_sq_d2;
        // 12: autocorr lag 1, 13: lag 2
        double xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xd[j] - mean;
        double den = 0.0;
        for (int j = 0; j < 64; j++) den += xc[j] * xc[j];
        double num1 = 0.0, num2 = 0.0;
        for (int j = 0; j < 63; j++) num1 += xc[j] * xc[j+1];
        for (int j = 0; j < 62; j++) num2 += xc[j] * xc[j+2];
        feat[12] = (den == 0) ? 0.0 : num1 / den;
        feat[13] = (den == 0) ? 0.0 : num2 / den;
        // 14: kurtosis, 15: skewness
        double m3 = 0.0, m4 = 0.0;
        for (int j = 0; j < 64; j++) {
            double d = xc[j];
            double d2 = d * d;
            m3 += d2 * d;
            m4 += d2 * d2;
        }
        m3 /= 64.0; m4 /= 64.0;
        double v2 = var;
        feat[14] = (v2 == 0) ? 0.0 : (m4 / (v2 * v2) - 3.0);
        feat[15] = (v2 == 0) ? 0.0 : (m3 / (v2 * sqrt(v2)));

        // standardize and compute logit
        double logit = b[0];
        for (int j = 0; j < 16; j++) {
            double z = (feat[j] - f_mean[j]) / f_std[j];
            logit += z * w[j];
        }
        out_byte = (logit > 0.0) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```