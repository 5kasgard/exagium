```hypothesis
Family: label-featlog (logistic regression on handcrafted statistical features).
Why: The anomalies (spike, level shift, frequency change) in 64-sample sinusoids manifest as clear changes in global statistics (mean, variance, differences, autocorrelations). A small set of 10 features captures these, yielding a tiny model (10 weights + bias) that is faster than label-linear's 64×256 lookup tables and more accurate by focusing on signal-wide properties.
Failure signal: If dev accuracy is below label-linear, the anomalies are too local/subtle for global statistics and require position-sensitive patterns.
```
```python
"""label-featlog: logistic regression on 10 handcrafted features for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (computed on raw uint8 bytes, treated as float):
  0 mean, 1 variance, 2 max-min, 3 mean abs 1st diff, 4 max abs 1st diff,
  5 mean abs 2nd diff, 6 max abs 2nd diff, 7 autocorr lag1, 8 autocorr lag2, 9 zero-crossing rate (after centering).
Standardize features (z-score) on training set. Train binary logistic regression with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Weights file: magic 0x46454C31, int32 nfeat=10, float32 mean[10], std[10], w[10], bias."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454C31  # 'FEL1'
NFEAT = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8 -> (n, 10) float64
    n = X.shape[0]
    f = np.zeros((n, NFEAT), dtype=np.float64)
    x = X.astype(np.float64)
    # 0: mean
    f[:,0] = x.mean(axis=1)
    # 1: variance
    f[:,1] = x.var(axis=1)
    # 2: max-min
    f[:,2] = x.max(axis=1) - x.min(axis=1)
    # 1st diff
    d1 = np.diff(x, axis=1)
    ad1 = np.abs(d1)
    f[:,3] = ad1.mean(axis=1)
    f[:,4] = ad1.max(axis=1)
    # 2nd diff
    d2 = np.diff(d1, axis=1)
    ad2 = np.abs(d2)
    f[:,5] = ad2.mean(axis=1)
    f[:,6] = ad2.max(axis=1)
    # autocorr lag1, lag2
    xc = x - x.mean(axis=1, keepdims=True)
    var = xc.var(axis=1) + 1e-12
    f[:,7] = (xc[:,:-1] * xc[:,1:]).mean(axis=1) / var
    f[:,8] = (xc[:,:-2] * xc[:,2:]).mean(axis=1) / var
    # zero-crossing rate (after centering)
    signs = np.sign(xc)
    zc = (signs[:,:-1] * signs[:,1:] < 0).sum(axis=1)
    f[:,9] = zc / 63.0
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)
    F = extract_features(X)  # (n, 10)
    # standardize
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n, k = Z.shape
    # logistic regression weights (k,) and bias
    w = (rng.uniform(-1, 1, k) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.float32(0.0)
    params = [w, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # sigmoid gradient
            logits = z @ w + b
            p = 1.0 / (1.0 + np.exp(-logits))
            g = (p - yy).astype(np.float32)  # (batch,)
            grad_w = (z.T @ g).astype(np.float32) / len(yy) + L2 * w
            grad_b = g.mean().astype(np.float32)
            t += 1
            for i, (p_arr, gr) in enumerate(zip(params, [grad_w, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p_arr -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights
    out = struct.pack("<2i", MAGIC, NFEAT)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-featlog inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1).
 * Weights format: int32 magic(0x46454C31), int32 nfeat(10),
 * float32 mean[10], std[10], w[10], float32 bias. */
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
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x46454C31 || hdr[1] != 10) { fprintf(stderr, "bad weights magic/nfeat\n"); return 3; }
    const float *mean = (const float *)(hdr + 2);
    const float *std  = mean + 10;
    const float *w    = std + 10;
    const float *bias = w + 10;
    long expected = 8 + 10*4*3 + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* compute features on the fly */
        double sum = 0.0, sum2 = 0.0;
        int minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            int v = xi[j];
            sum += v; sum2 += (double)v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        double mean_x = sum / 64.0;
        double var_x = sum2 / 64.0 - mean_x * mean_x;
        feat[0] = (float)mean_x;
        feat[1] = (float)var_x;
        feat[2] = (float)(maxv - minv);
        /* 1st diff */
        double sum_ad1 = 0.0, max_ad1 = 0.0;
        double prev = xi[0];
        for (int j = 1; j < 64; j++) {
            double d = xi[j] - prev;
            double ad = d >= 0 ? d : -d;
            sum_ad1 += ad;
            if (ad > max_ad1) max_ad1 = ad;
            prev = xi[j];
        }
        feat[3] = (float)(sum_ad1 / 63.0);
        feat[4] = (float)max_ad1;
        /* 2nd diff */
        double sum_ad2 = 0.0, max_ad2 = 0.0;
        double d1_prev = xi[1] - xi[0];
        for (int j = 2; j < 64; j++) {
            double d1 = xi[j] - xi[j-1];
            double d2 = d1 - d1_prev;
            double ad2 = d2 >= 0 ? d2 : -d2;
            sum_ad2 += ad2;
            if (ad2 > max_ad2) max_ad2 = ad2;
            d1_prev = d1;
        }
        feat[5] = (float)(sum_ad2 / 62.0);
        feat[6] = (float)max_ad2;
        /* autocorr lag1, lag2 */
        double sum_lag1 = 0.0, sum_lag2 = 0.0;
        for (int j = 0; j < 64; j++) {
            double xc = xi[j] - mean_x;
            if (j < 63) sum_lag1 += xc * (xi[j+1] - mean_x);
            if (j < 62) sum_lag2 += xc * (xi[j+2] - mean_x);
        }
        double var = var_x + 1e-12;
        feat[7] = (float)(sum_lag1 / 63.0 / var);
        feat[8] = (float)(sum_lag2 / 62.0 / var);
        /* zero-crossing rate */
        int zc = 0;
        double prev_sign = (xi[0] - mean_x) >= 0 ? 1.0 : -1.0;
        for (int j = 1; j < 64; j++) {
            double cur_sign = (xi[j] - mean_x) >= 0 ? 1.0 : -1.0;
            if (cur_sign * prev_sign < 0) zc++;
            prev_sign = cur_sign;
        }
        feat[9] = (float)zc / 63.0f;
        /* standardize and compute logit */
        float logit = bias[0];
        for (int f = 0; f < 10; f++) {
            float z = (feat[f] - mean[f]) / std[f];
            logit += z * w[f];
        }
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```