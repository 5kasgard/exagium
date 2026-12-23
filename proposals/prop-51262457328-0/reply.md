```hypothesis
Family: label-temporal. Anomalies (spike, level shift, frequency change) manifest in temporal statistics of the 64-sample window, not just marginal byte distributions. A linear classifier on 8 handcrafted features (mean, std, max|diff|, mean|diff|, max|diff2|, zero-crossings, lag-1 autocorrelation, high-freq energy) computed from dequantized samples captures these signatures with ~100x fewer parameters than label-linear's per-byte tables. Expect higher dev accuracy and lower CPU cost. Failure if quantization to bytes destroys the temporal signal or if anomalies don't affect these statistics.
```
```python
"""label-temporal: temporal features + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (8): mean, std, max|dx|, mean|dx|, max|dx2|, zero_cross(dx), acf1, sum(dx2^2).
Dequantize: x = (byte/255)*8 - 4. Standardize features on train, then Adam logistic regression.
Exports: magic 0x54454D50, d, n_feat, C, feat_mean[n_feat], feat_std[n_feat], W[n_feat][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 rounded -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0 * 8.0) - 4.0

def compute_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n, d = X_bytes.shape
    X = dequantize(X_bytes)  # (n, 64) float32
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    # mean, std
    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)
    # first diff
    dx = X[:, 1:] - X[:, :-1]  # (n, 63)
    adx = np.abs(dx)
    feats[:, 2] = adx.max(axis=1)           # max|dx|
    feats[:, 3] = adx.mean(axis=1)          # mean|dx|
    # second diff
    dx2 = dx[:, 1:] - dx[:, :-1]  # (n, 62)
    adx2 = np.abs(dx2)
    feats[:, 4] = adx2.max(axis=1)          # max|dx2|
    # zero crossings of dx
    feats[:, 5] = ((dx[:, 1:] * dx[:, :-1]) < 0).sum(axis=1).astype(np.float32)
    # lag-1 autocorrelation
    x0 = X[:, :-1]; x1 = X[:, 1:]
    num = (x0 * x1).sum(axis=1)
    den = np.sqrt((x0*x0).sum(axis=1) * (x1*x1).sum(axis=1)) + 1e-8
    feats[:, 6] = num / den
    # high-freq energy: sum of squared second differences
    feats[:, 7] = (dx2 * dx2).sum(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # compute features
    Z = compute_features(X_bytes)  # (n, 8)
    n, k = Z.shape
    assert k == N_FEAT

    # standardize features on training data
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # logistic regression weights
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
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    # magic, d, n_feat, C
    out = struct.pack("<4i", 0x54454D50, X_bytes.shape[1], N_FEAT, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-temporal infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights format: magic 0x54454D50, int32 d, n_feat, C; float32 feat_mean[8], feat_std[8], W[8][2], b[2].
 * Features computed on dequantized samples: x = byte/255*8 - 4. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_feat = hd[2], C = hd[3];
    if (d != 64 || n_feat != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * n_feat * 2 + 4L * n_feat * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + n_feat;
    const float *W = feat_std + n_feat;
    const float *b = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // dequantize to float[64]
        float samp[64];
        for (int j = 0; j < 64; j++) samp[j] = xi[j] / 255.0f * 8.0f - 4.0f;

        // feature 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += samp[j];
        feat[0] = sum / 64.0f;

        // feature 1: std
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = samp[j] - feat[0]; var += d * d; }
        feat[1] = sqrtf(var / 64.0f);

        // first differences
        float dx[63];
        for (int j = 0; j < 63; j++) dx[j] = samp[j+1] - samp[j];

        // feature 2: max|dx|, feature 3: mean|dx|
        float max_adx = 0.0f, sum_adx = 0.0f;
        for (int j = 0; j < 63; j++) {
            float a = fabsf(dx[j]);
            if (a > max_adx) max_adx = a;
            sum_adx += a;
        }
        feat[2] = max_adx;
        feat[3] = sum_adx / 63.0f;

        // second differences
        float dx2[62];
        for (int j = 0; j < 62; j++) dx2[j] = dx[j+1] - dx[j];

        // feature 4: max|dx2|
        float max_adx2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float a = fabsf(dx2[j]);
            if (a > max_adx2) max_adx2 = a;
        }
        feat[4] = max_adx2;

        // feature 5: zero crossings of dx
        int zc = 0;
        for (int j = 0; j < 62; j++) if (dx[j] * dx[j+1] < 0.0f) zc++;
        feat[5] = (float)zc;

        // feature 6: lag-1 autocorrelation
        float num = 0.0f, den0 = 0.0f, den1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            num += samp[j] * samp[j+1];
            den0 += samp[j] * samp[j];
            den1 += samp[j+1] * samp[j+1];
        }
        feat[6] = num / (sqrtf(den0 * den1) + 1e-8f);

        // feature 7: sum of squared second differences (high-freq energy)
        float hf = 0.0f;
        for (int j = 0; j < 62; j++) hf += dx2[j] * dx2[j];
        feat[7] = hf;

        // standardize and linear classification
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < n_feat; f++) {
            float z = (feat[f] - feat_mean[f]) / feat_std[f];
            for (int c = 0; c < C; c++) score[c] += z * W[(long)f * C + c];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```