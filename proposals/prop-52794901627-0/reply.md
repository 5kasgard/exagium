```hypothesis
Family: label-diffline (linear classifier on temporal difference statistics).
Why: Anomalies manifest as spikes (large 1st/2nd derivatives), level shifts (mean change), and frequency changes (zero-crossing rate). A linear model on 14 engineered features (mean, std, max-abs of raw/1st-diff/2nd-diff, zero-crossing rates, skew, kurtosis) concentrates the anomaly signal, outperforming raw-byte linear (0.9695) at far lower cost than CNNs.
Failure: dev accuracy < 0.97 or instructions/item > 10000.
```
```python
"""label-diffline: linear classifier on 14 temporal features per 64-byte window.
python3 -s -P train.py card.json train.in train.key weights.bin
Features: mean/std/maxabs of x, dx, d2x; zero-crossing rates of dx and x-mean; skew/kurtosis of x.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Weights format: magic 0x44464C31, n_feat=14, n_class=2; float32 W[14][2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44464C31  # "DFL1"
N_FEAT = 14


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean(x), 1: std(x)
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    # 1st differences (63)
    dx = x[:, 1:] - x[:, :-1]
    f[:, 2] = dx.mean(axis=1)          # mean(dx)
    f[:, 3] = dx.std(axis=1)           # std(dx)
    f[:, 4] = np.abs(dx).max(axis=1)   # max|dx|
    # 2nd differences (62)
    d2x = dx[:, 1:] - dx[:, :-1]
    f[:, 5] = d2x.mean(axis=1)
    f[:, 6] = d2x.std(axis=1)
    f[:, 7] = np.abs(d2x).max(axis=1)
    # zero-crossing rate of dx
    sgn_dx = np.sign(dx)
    zcr_dx = (sgn_dx[:, 1:] != sgn_dx[:, :-1]).sum(axis=1) / 62.0
    f[:, 8] = zcr_dx
    # zero-crossing rate of x - mean(x)
    xc = x - f[:, 0:1]
    sgn_xc = np.sign(xc)
    zcr_x = (sgn_xc[:, 1:] != sgn_xc[:, :-1]).sum(axis=1) / 63.0
    f[:, 9] = zcr_x
    # skewness and kurtosis of x
    xc3 = xc ** 3
    xc4 = xc ** 4
    std3 = (f[:, 1] ** 3) + 1e-8
    std4 = (f[:, 1] ** 4) + 1e-8
    f[:, 10] = xc3.mean(axis=1) / std3          # skew
    f[:, 11] = xc4.mean(axis=1) / std4 - 3.0    # excess kurtosis
    # extra: mean(|dx|), max(x)-min(x)
    f[:, 12] = np.abs(dx).mean(axis=1)
    f[:, 13] = x.max(axis=1) - x.min(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    Z = extract_features(X)
    n, k = Z.shape
    assert k == N_FEAT
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-diffline infer: ./infer weights.bin in.rec N
 * Computes 14 temporal features from 64-byte window, then linear classification.
 * Weights format: magic 0x44464C31, n_feat=14, n_class=2; float32 W[14][2], b[2]. */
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
    if (nw < 12 || hd[0] != 0x44464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 14 || C != 2 || nw != 12 + 4L * (n_feat * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 3);
    const float *b = W + n_feat * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[14], score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* convert to float */
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        /* mean, std */
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        float std = sqrtf(var / 64.0f + 1e-8f);
        feat[0] = mean; feat[1] = std;
        /* 1st differences */
        float dx[63];
        for (int j = 0; j < 63; j++) dx[j] = xf[j+1] - xf[j];
        float mean_dx = 0.0f, var_dx = 0.0f, max_abs_dx = 0.0f;
        for (int j = 0; j < 63; j++) { mean_dx += dx[j]; float ad = fabsf(dx[j]); if (ad > max_abs_dx) max_abs_dx = ad; }
        mean_dx /= 63.0f;
        for (int j = 0; j < 63; j++) { float d = dx[j] - mean_dx; var_dx += d * d; }
        feat[2] = mean_dx; feat[3] = sqrtf(var_dx / 63.0f); feat[4] = max_abs_dx;
        /* 2nd differences */
        float d2x[62];
        for (int j = 0; j < 62; j++) d2x[j] = dx[j+1] - dx[j];
        float mean_d2x = 0.0f, var_d2x = 0.0f, max_abs_d2x = 0.0f;
        for (int j = 0; j < 62; j++) { mean_d2x += d2x[j]; float ad = fabsf(d2x[j]); if (ad > max_abs_d2x) max_abs_d2x = ad; }
        mean_d2x /= 62.0f;
        for (int j = 0; j < 62; j++) { float d = d2x[j] - mean_d2x; var_d2x += d * d; }
        feat[5] = mean_d2x; feat[6] = sqrtf(var_d2x / 62.0f); feat[7] = max_abs_d2x;
        /* zero-crossing rate of dx */
        int zcr_dx = 0;
        for (int j = 1; j < 63; j++) {
            float a = dx[j-1], b = dx[j];
            float sa = (a > 0) - (a < 0), sb = (b > 0) - (b < 0);
            if (sa != sb) zcr_dx++;
        }
        feat[8] = (float)zcr_dx / 62.0f;
        /* zero-crossing rate of x - mean */
        int zcr_x = 0;
        for (int j = 1; j < 64; j++) {
            float a = xf[j-1] - mean, b = xf[j] - mean;
            float sa = (a > 0) - (a < 0), sb = (b > 0) - (b < 0);
            if (sa != sb) zcr_x++;
        }
        feat[9] = (float)zcr_x / 63.0f;
        /* skewness and kurtosis */
        float m3 = 0.0f, m4 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean;
            float d2 = d * d;
            m3 += d2 * d;
            m4 += d2 * d2;
        }
        m3 /= 64.0f; m4 /= 64.0f;
        feat[10] = m3 / (std * std * std);
        feat[11] = m4 / (std * std * std * std) - 3.0f;
        /* mean |dx| and range */
        float mean_abs_dx = 0.0f, xmin = xf[0], xmax = xf[0];
        for (int j = 0; j < 63; j++) mean_abs_dx += fabsf(dx[j]);
        for (int j = 1; j < 64; j++) { if (xf[j] < xmin) xmin = xf[j]; if (xf[j] > xmax) xmax = xf[j]; }
        feat[12] = mean_abs_dx / 63.0f;
        feat[13] = xmax - xmin;
        /* linear scores */
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < 14; f++) {
            score[0] += feat[f] * W[f * 2 + 0];
            score[1] += feat[f] * W[f * 2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```