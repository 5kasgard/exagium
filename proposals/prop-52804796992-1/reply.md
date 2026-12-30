```hypothesis
Family: anomstat (anomaly statistics). Handcrafted features targeting the three anomaly types (spike: max consecutive diff; level shift: half-window mean diff; frequency change: half-window zero-crossing diff) plus 13 other statistical moments, fed to a tiny logistic regression. This exploits known anomaly structure for high accuracy at very low inference cost (feature extract + linear dot product). Failure if dev accuracy < 0.975 or instructions/item > 8000.
```
```python
"""anomstat: handcrafted time-series features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic(0x41535431), nfeat, nclass; float32 feat_mean[nfeat], feat_std[nfeat], W[nfeat][nclass], b[nclass]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x41535431  # "AST1"
NFEAT = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, NFEAT), dtype=np.float32)
    xf = X.astype(np.float32)
    # 0: mean
    f[:, 0] = xf.mean(axis=1)
    # 1: std
    f[:, 1] = xf.std(axis=1)
    # 2: mean first half (0:32)
    f[:, 2] = xf[:, :32].mean(axis=1)
    # 3: mean second half (32:64)
    f[:, 3] = xf[:, 32:].mean(axis=1)
    # 4: mean diff (level shift)
    f[:, 4] = f[:, 2] - f[:, 3]
    # 5: max abs consecutive diff (spike)
    diff = np.abs(xf[:, 1:] - xf[:, :-1])
    f[:, 5] = diff.max(axis=1)
    # 6: zero crossings first half (threshold 127.5)
    # 7: zero crossings second half
    # 8: zc diff (frequency change)
    thresh = 127.5
    sign_first = np.sign(xf[:, :32] - thresh)
    sign_second = np.sign(xf[:, 32:] - thresh)
    zc_first = np.sum(sign_first[:, 1:] != sign_first[:, :-1], axis=1)
    zc_second = np.sum(sign_second[:, 1:] != sign_second[:, :-1], axis=1)
    f[:, 6] = zc_first
    f[:, 7] = zc_second
    f[:, 8] = zc_first - zc_second
    # 9: var first half
    f[:, 9] = xf[:, :32].var(axis=1)
    # 10: var second half
    f[:, 10] = xf[:, 32:].var(axis=1)
    # 11: var diff
    f[:, 11] = f[:, 9] - f[:, 10]
    # 12: autocorr lag 1 first half
    # 13: autocorr lag 1 second half
    xf1 = xf[:, :32]
    xf2 = xf[:, 32:]
    mu1 = xf1.mean(axis=1, keepdims=True)
    mu2 = xf2.mean(axis=1, keepdims=True)
    num1 = np.sum((xf1[:, :-1] - mu1) * (xf1[:, 1:] - mu1), axis=1)
    den1 = np.sum((xf1 - mu1) ** 2, axis=1) + 1e-8
    num2 = np.sum((xf2[:, :-1] - mu2) * (xf2[:, 1:] - mu2), axis=1)
    den2 = np.sum((xf2 - mu2) ** 2, axis=1) + 1e-8
    f[:, 12] = num1 / den1
    f[:, 13] = num2 / den2
    # 14: min
    f[:, 14] = xf.min(axis=1)
    # 15: max
    f[:, 15] = xf.max(axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)
    # Extract features
    F = extract_features(X)
    # Normalize features (z-score)
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)
    n, k = Z.shape
    assert k == NFEAT
    # Logistic regression (linear softmax)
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
            # Softmax gradient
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
    # Write weights
    out = struct.pack("<3i", MAGIC, NFEAT, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* anomstat inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights: magic(0x41535431), nfeat, nclass; float32 feat_mean[nfeat], feat_std[nfeat], W[nfeat][nclass], b[nclass]. */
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
    if (nw < 12 || hd[0] != 0x41535431) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    if (nfeat != 16 || nclass != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t exp = 12 + (size_t)nfeat * 2 * 4 + (size_t)nfeat * nclass * 4 + (size_t)nclass * 4;
    if (nw != (long)exp) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + nfeat;
    const float *W = feat_std + nfeat;
    const float *b = W + (size_t)nfeat * nclass;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // Compute features
        float sum = 0, sum2 = 0;
        float sum_fh = 0, sum_sh = 0;
        float sum2_fh = 0, sum2_sh = 0;
        float max_diff = 0;
        int zc_fh = 0, zc_sh = 0;
        float autoc_num_fh = 0, autoc_den_fh = 0;
        float autoc_num_sh = 0, autoc_den_sh = 0;
        float minv = 255, maxv = 0;
        float prev = xi[0];
        float xf[64];
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            xf[j] = v;
            sum += v;
            sum2 += v * v;
            if (j < 32) sum_fh += v; else sum_sh += v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
            if (j > 0) {
                float d = v - prev;
                if (d < 0) d = -d;
                if (d > max_diff) max_diff = d;
            }
            prev = v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        if (var < 0) var = 0;
        feat[0] = mean;
        feat[1] = sqrtf(var);
        float mean_fh = sum_fh / 32.0f;
        float mean_sh = sum_sh / 32.0f;
        feat[2] = mean_fh;
        feat[3] = mean_sh;
        feat[4] = mean_fh - mean_sh;
        feat[5] = max_diff;
        // Zero crossings (threshold 127.5)
        float thresh = 127.5f;
        int prev_sign_fh = (xf[0] > thresh) ? 1 : -1;
        int prev_sign_sh = (xf[32] > thresh) ? 1 : -1;
        for (int j = 1; j < 32; j++) {
            int s = (xf[j] > thresh) ? 1 : -1;
            if (s != prev_sign_fh) zc_fh++;
            prev_sign_fh = s;
        }
        for (int j = 33; j < 64; j++) {
            int s = (xf[j] > thresh) ? 1 : -1;
            if (s != prev_sign_sh) zc_sh++;
            prev_sign_sh = s;
        }
        feat[6] = (float)zc_fh;
        feat[7] = (float)zc_sh;
        feat[8] = (float)(zc_fh - zc_sh);
        // Variances and autocorr
        float var_fh = 0, var_sh = 0;
        for (int j = 0; j < 32; j++) {
            float d = xf[j] - mean_fh;
            var_fh += d * d;
        }
        for (int j = 32; j < 64; j++) {
            float d = xf[j] - mean_sh;
            var_sh += d * d;
        }
        var_fh /= 32.0f; var_sh /= 32.0f;
        feat[9] = var_fh;
        feat[10] = var_sh;
        feat[11] = var_fh - var_sh;
        // Autocorr lag 1
        for (int j = 0; j < 31; j++) {
            autoc_num_fh += (xf[j] - mean_fh) * (xf[j+1] - mean_fh);
            autoc_den_fh += (xf[j] - mean_fh) * (xf[j] - mean_fh);
        }
        for (int j = 32; j < 63; j++) {
            autoc_num_sh += (xf[j] - mean_sh) * (xf[j+1] - mean_sh);
            autoc_den_sh += (xf[j] - mean_sh) * (xf[j] - mean_sh);
        }
        feat[12] = (autoc_den_fh > 1e-8) ? autoc_num_fh / autoc_den_fh : 0.0f;
        feat[13] = (autoc_den_sh > 1e-8) ? autoc_num_sh / autoc_den_sh : 0.0f;
        feat[14] = minv;
        feat[15] = maxv;
        // Normalize and classify
        for (int c = 0; c < 2; c++) score[c] = b[c];
        for (int f = 0; f < 16; f++) {
            float z = (feat[f] - feat_mean[f]) / feat_std[f];
            score[0] += z * W[f * 2 + 0];
            score[1] += z * W[f * 2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```