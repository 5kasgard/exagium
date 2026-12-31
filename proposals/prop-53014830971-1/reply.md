```hypothesis
The anomaly windows contain deviations from a smooth sinusoidal pattern (spikes, level shifts, frequency changes) that are not well captured by per-byte independent embeddings. A lightweight autoregressive feature extractor (differences, autocorrelations, zero-crossings) followed by logistic regression will capture these temporal anomalies with higher accuracy and lower cost than label-linear.
```
```python
"""ARFEAT family: autoregressive features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x41524645  # 'ARFE'
NFEAT = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, NFEAT) float32"""
    n = X_bytes.shape[0]
    f = np.empty((n, NFEAT), dtype=np.float32)
    # convert to float in original scale: (byte/255)*8 - 4
    x = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # (n,64)
    d1 = x[:, 1:] - x[:, :-1]          # (n,63)
    d2 = d1[:, 1:] - d1[:, :-1]        # (n,62)
    for i in range(n):
        xi = x[i]
        d1i = d1[i]
        d2i = d2[i]
        # 0: mean
        f[i,0] = xi.mean()
        # 1: std
        f[i,1] = xi.std()
        # 2: max
        f[i,2] = xi.max()
        # 3: min
        f[i,3] = xi.min()
        # 4: mean d1
        f[i,4] = d1i.mean()
        # 5: std d1
        f[i,5] = d1i.std()
        # 6: max d1
        f[i,6] = d1i.max()
        # 7: min d1
        f[i,7] = d1i.min()
        # 8: mean d2
        f[i,8] = d2i.mean()
        # 9: std d2
        f[i,9] = d2i.std()
        # 10: max d2
        f[i,10] = d2i.max()
        # 11: min d2
        f[i,11] = d2i.min()
        # autocorrelations at lags 1..4
        for lag, idx in enumerate([12,13,14,15]):
            if lag+1 < 64:
                ac = np.corrcoef(xi[:-lag-1], xi[lag+1:])[0,1]
                f[i,idx] = 0.0 if np.isnan(ac) else ac
            else:
                f[i,idx] = 0.0
        # 16: zero crossings of d1
        signs = np.sign(d1i)
        f[i,16] = np.sum(signs[:-1] * signs[1:] < 0)
        # 17: max abs d1
        f[i,17] = np.max(np.abs(d1i))
        # 18: max abs d2
        f[i,18] = np.max(np.abs(d2i))
        # 19: range
        f[i,19] = xi.max() - xi.min()
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]  # 2
    # features
    X_feat = extract_features(X_bytes)
    n, d = X_feat.shape
    assert d == NFEAT
    # normalize features
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X_norm = (X_feat - feat_mean) / feat_std
    # logistic regression weights (for class 1 vs class 0)
    rng = np.random.default_rng(SEED)
    w = rng.normal(0, 0.01, size=d).astype(np.float32)
    b = np.float32(0.0)
    # Adam state
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_norm[idx]
            yb = y[idx]
            # scores for class 1
            scores = xb @ w + b
            p1 = 1.0 / (1.0 + np.exp(-scores))
            # gradient for binary cross entropy
            grad = p1 - yb  # (B,)
            gw = (xb.T @ grad) / len(yb) + L2 * w
            gb = grad.mean()
            t += 1
            # Adam update
            m_w = 0.9 * m_w + 0.1 * gw
            v_w = 0.999 * v_w + 0.001 * gw * gw
            m_b = 0.9 * m_b + 0.1 * gb
            v_b = 0.999 * v_b + 0.001 * gb * gb
            w -= LR * (m_w / (1 - 0.9**t)) / (np.sqrt(v_w / (1 - 0.999**t)) + 1e-8)
            b -= LR * (m_b / (1 - 0.9**t)) / (np.sqrt(v_b / (1 - 0.999**t)) + 1e-8)
    # pack weights
    out = struct.pack("<2i", MAGIC, NFEAT)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    expected = 8 + 4*NFEAT*2 + 4*NFEAT + 4
    assert len(out) == expected, f"size {len(out)} != {expected}"
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* ARFEAT infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 8 || hd[0] != 0x41524645) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1];
    if (nfeat != 20) { fprintf(stderr, "bad nfeat %d\n", nfeat); return 3; }
    long expected = 8 + 4L * nfeat * 2 + 4L * nfeat + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    float *feat_mean = (float *)(hd + 2);
    float *feat_std = feat_mean + nfeat;
    float *w = feat_std + nfeat;
    float b = w[nfeat];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[20];
    float xf[64], d1[63], d2[62];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert to float
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        // d1
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        // d2
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];
        // features
        float sum = 0, sum2 = 0, maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            sum += xf[j];
            float v = xf[j];
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) sum2 += (xf[j] - mean) * (xf[j] - mean);
        float std = sqrtf(sum2 / 64.0f);
        f[0] = mean; f[1] = std; f[2] = maxv; f[3] = minv;
        // d1 stats
        sum = 0; sum2 = 0; maxv = -1e9; minv = 1e9;
        for (int j = 0; j < 63; j++) {
            sum += d1[j];
            float v = d1[j];
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        mean = sum / 63.0f;
        for (int j = 0; j < 63; j++) sum2 += (d1[j] - mean) * (d1[j] - mean);
        std = sqrtf(sum2 / 63.0f);
        f[4] = mean; f[5] = std; f[6] = maxv; f[7] = minv;
        // d2 stats
        sum = 0; sum2 = 0; maxv = -1e9; minv = 1e9;
        for (int j = 0; j < 62; j++) {
            sum += d2[j];
            float v = d2[j];
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        mean = sum / 62.0f;
        for (int j = 0; j < 62; j++) sum2 += (d2[j] - mean) * (d2[j] - mean);
        std = sqrtf(sum2 / 62.0f);
        f[8] = mean; f[9] = std; f[10] = maxv; f[11] = minv;
        // autocorrelations lag 1..4
        for (int lag = 1; lag <= 4; lag++) {
            if (lag < 64) {
                float mean1 = 0, mean2 = 0, cov = 0, var1 = 0, var2 = 0;
                int m = 64 - lag;
                for (int j = 0; j < m; j++) mean1 += xf[j];
                for (int j = lag; j < 64; j++) mean2 += xf[j];
                mean1 /= m; mean2 /= m;
                for (int j = 0; j < m; j++) {
                    float d1 = xf[j] - mean1;
                    float d2 = xf[j+lag] - mean2;
                    cov += d1 * d2;
                    var1 += d1 * d1;
                    var2 += d2 * d2;
                }
                if (var1 > 0 && var2 > 0) f[11+lag] = cov / sqrtf(var1 * var2);
                else f[11+lag] = 0.0f;
            } else {
                f[11+lag] = 0.0f;
            }
        }
        // zero crossings of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            if ((d1[j] > 0 && d1[j+1] < 0) || (d1[j] < 0 && d1[j+1] > 0)) zc++;
        }
        f[16] = (float)zc;
        // max abs d1
        float maxabs = 0;
        for (int j = 0; j < 63; j++) { float a = fabsf(d1[j]); if (a > maxabs) maxabs = a; }
        f[17] = maxabs;
        // max abs d2
        maxabs = 0;
        for (int j = 0; j < 62; j++) { float a = fabsf(d2[j]); if (a > maxabs) maxabs = a; }
        f[18] = maxabs;
        // range
        f[19] = f[2] - f[3];
        // normalize
        for (int j = 0; j < 20; j++) f[j] = (f[j] - feat_mean[j]) / feat_std[j];
        // score
        float score = b;
        for (int j = 0; j < 20; j++) score += f[j] * w[j];
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```