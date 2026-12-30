```hypothesis
Family: label-temporal-stats — logistic regression on 14 handcrafted temporal statistics per 64-sample window (mean, std, min, max, 1st/2nd diff extrema, diff energies, autocorr lags 1–2, zero-crossing rate, peak-to-peak). Anomalies (spike, level shift, frequency change) manifest as distinct deviations in these statistics from clean sinusoids, which per-byte independent features (label-linear) cannot capture efficiently. The model has ~14 params vs 16k+ for label-linear, so inference is ~1000× fewer FLOPs. If dev accuracy does not exceed label-linear by ≥1 pp, the handcrafted stats are insufficient and a learned temporal encoder (e.g., 1D conv) is needed.
```
```python
"""label-temporal-stats: logistic regression on 14 temporal statistics per 64-byte window.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D50  # "TEMP"
N_FEAT = 14


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8 -> (n, 14) float64
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float64)
    x = X.astype(np.float64)
    # 0: mean, 1: std, 2: max, 3: min
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1, ddof=0)
    f[:, 2] = x.max(axis=1)
    f[:, 3] = x.min(axis=1)
    # first differences (63)
    d1 = x[:, 1:] - x[:, :-1]
    # 4: max d1, 5: min d1, 8: energy d1
    f[:, 4] = d1.max(axis=1)
    f[:, 5] = d1.min(axis=1)
    f[:, 8] = (d1 * d1).sum(axis=1)
    # second differences (62)
    d2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    # 6: max d2, 7: min d2, 9: energy d2
    f[:, 6] = d2.max(axis=1)
    f[:, 7] = d2.min(axis=1)
    f[:, 9] = (d2 * d2).sum(axis=1)
    # 10: autocorr lag 1, 11: autocorr lag 2
    xc = x - f[:, 0:1]
    var = (xc * xc).sum(axis=1)
    # avoid div by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        ac1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / var
        ac2 = (xc[:, :-2] * xc[:, 2:]).sum(axis=1) / var
    f[:, 10] = np.nan_to_num(ac1, nan=0.0, posinf=0.0, neginf=0.0)
    f[:, 11] = np.nan_to_num(ac2, nan=0.0, posinf=0.0, neginf=0.0)
    # 12: zero-crossing rate of centered signal
    zc = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1)
    f[:, 12] = zc.astype(np.float64)
    # 13: peak-to-peak
    f[:, 13] = f[:, 2] - f[:, 3]
    return f


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    F = compute_features(X)
    # standardize features
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0, ddof=0)
    f_std[f_std == 0] = 1.0
    Z = (F - f_mean) / f_std
    Z = Z.astype(np.float32)
    # logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, N_FEAT) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.float32(0.0)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.float32(0.0), np.float32(0.0)
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            # stable sigmoid + BCE gradient
            max_logits = np.maximum(logits, 0)
            log_exp = max_logits + np.log1p(np.exp(-np.abs(logits)))
            p1 = np.exp(logits - log_exp)  # sigmoid
            grad = p1 - yy  # (p - y)
            gW = (z.T @ grad) / len(yy) + L2 * W
            gb = grad.mean() + L2 * b
            t += 1
            # Adam update
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    # write weights.bin: magic, n_feat, mean[14], std[14], W[14], b
    out = struct.pack("<2i", MAGIC, N_FEAT)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-temporal-stats inference: ./infer weights.bin in.rec N
 * Computes 14 temporal stats per 64-byte window, standardizes, dot with weights, outputs class 0/1. */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x54454D50) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hd[1];
    if (n_feat != 14) { fprintf(stderr, "expected 14 features, got %d\n", n_feat); return 3; }
    size_t expect = 8 + 14L * 4 * 3 + 4; // magic, n_feat, mean[14], std[14], W[14], b
    if (nw != (long)expect) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expect); return 3; }
    const float *f_mean = (const float *)(wbuf + 8);
    const float *f_std  = f_mean + 14;
    const float *W      = f_std + 14;
    const float *b      = W + 14;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat[14];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // compute features in double
        double sum = 0, sum2 = 0;
        double maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            double v = xi[j];
            sum += v; sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        double mean = sum / 64.0;
        double var = sum2 / 64.0 - mean * mean;
        double std = var > 0 ? sqrt(var) : 1.0;
        feat[0] = mean;
        feat[1] = std;
        feat[2] = maxv;
        feat[3] = minv;
        // first diff
        double max_d1 = -1e9, min_d1 = 1e9, energy_d1 = 0;
        double prev = xi[0];
        for (int j = 1; j < 64; j++) {
            double cur = xi[j];
            double d = cur - prev;
            if (d > max_d1) max_d1 = d;
            if (d < min_d1) min_d1 = d;
            energy_d1 += d * d;
            prev = cur;
        }
        feat[4] = max_d1;
        feat[5] = min_d1;
        feat[8] = energy_d1;
        // second diff
        double max_d2 = -1e9, min_d2 = 1e9, energy_d2 = 0;
        double x0 = xi[0], x1 = xi[1];
        for (int j = 2; j < 64; j++) {
            double x2 = xi[j];
            double d = x2 - 2 * x1 + x0;
            if (d > max_d2) max_d2 = d;
            if (d < min_d2) min_d2 = d;
            energy_d2 += d * d;
            x0 = x1; x1 = x2;
        }
        feat[6] = max_d2;
        feat[7] = min_d2;
        feat[9] = energy_d2;
        // autocorr lag 1, 2
        double ac_num1 = 0, ac_num2 = 0, ac_den = 0;
        for (int j = 0; j < 64; j++) {
            double xc = xi[j] - mean;
            ac_den += xc * xc;
            if (j < 63) ac_num1 += xc * (xi[j+1] - mean);
            if (j < 62) ac_num2 += xc * (xi[j+2] - mean);
        }
        feat[10] = (ac_den > 0) ? ac_num1 / ac_den : 0.0;
        feat[11] = (ac_den > 0) ? ac_num2 / ac_den : 0.0;
        // zero-crossing rate
        int zc = 0;
        double xc_prev = xi[0] - mean;
        for (int j = 1; j < 64; j++) {
            double xc_cur = xi[j] - mean;
            if (xc_prev * xc_cur < 0) zc++;
            xc_prev = xc_cur;
        }
        feat[12] = (double)zc;
        // peak-to-peak
        feat[13] = maxv - minv;
        // standardize and dot
        double score = b[0];
        for (int f = 0; f < 14; f++) {
            double z = (feat[f] - f_mean[f]) / f_std[f];
            score += z * W[f];
        }
        unsigned char cls = (score > 0.0) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```