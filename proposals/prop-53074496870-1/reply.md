```hypothesis
The anomaly task injects structured temporal patterns (spikes, level shifts, frequency changes) into noisy sinusoids. A per-byte linear model cannot easily capture these multi-sample patterns. By extracting a fixed set of 16 hand-engineered temporal features (differences, segment statistics, zero-crossings) and training a logistic regression on them, we capture the relevant signal with far fewer parameters, yielding higher accuracy at similar CPU cost.
```
```python
"""Temporal feature + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic, F, C, float32 mean[F], std[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D31  # 'TEM1'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 16), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: max
    f[:, 2] = x.max(axis=1)
    # 3: min
    f[:, 3] = x.min(axis=1)
    # 4: range
    f[:, 4] = f[:, 2] - f[:, 3]
    # first differences (63)
    d1 = x[:, 1:] - x[:, :-1]
    # 5: mean of d1
    f[:, 5] = d1.mean(axis=1)
    # 6: std of d1
    f[:, 6] = d1.std(axis=1)
    # 7: max absolute d1
    f[:, 7] = np.abs(d1).max(axis=1)
    # 8: mean absolute d1
    f[:, 8] = np.abs(d1).mean(axis=1)
    # second differences (62)
    d2 = d1[:, 1:] - d1[:, :-1]
    # 9: max absolute d2
    f[:, 9] = np.abs(d2).max(axis=1)
    # 10: zero-crossing count of d1 (sign changes)
    sign = np.sign(d1)
    zc = (sign[:, 1:] * sign[:, :-1] < 0).sum(axis=1)
    f[:, 10] = zc.astype(np.float32)
    # segment means (4 segments of 16)
    f[:, 11] = x[:, 0:16].mean(axis=1)
    f[:, 12] = x[:, 16:32].mean(axis=1)
    f[:, 13] = x[:, 32:48].mean(axis=1)
    f[:, 14] = x[:, 48:64].mean(axis=1)
    # 15: first half mean - second half mean
    f[:, 15] = x[:, 0:32].mean(axis=1) - x[:, 32:64].mean(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = 16

    rng = np.random.default_rng(SEED)
    # extract features
    Z = extract_features(X)  # (n, F) float32
    # normalize
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    n, k = Z.shape
    assert k == F
    # logistic regression weights
    W = np.zeros((F, C), np.float32)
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

    # pack weights
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Temporal feature + logistic regression for anomaly detection.
 * ./infer weights.bin in.rec N
 * Weights format: magic(0x54454D31), F, C, mean[F], std[F], W[F][C], b[C] (all float32 LE). */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54454D31) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 16 || C != 2) { fprintf(stderr, "unexpected F=%d C=%d\n", F, C); return 3; }
    long expected = 12 + 4L * (2 * F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std = mean + F;
    const float *W = std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features on xi[0..63]
        float sum = 0.0f, sum2 = 0.0f;
        float maxv = -1e9f, minv = 1e9f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean_all = sum / 64.0f;
        float std_all = sqrtf(fmaxf(0.0f, sum2 / 64.0f - mean_all * mean_all));

        // first differences
        float d1[63];
        float sum_d1 = 0.0f, sum_d1_abs = 0.0f, max_d1_abs = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = (float)xi[j+1] - (float)xi[j];
            d1[j] = d;
            sum_d1 += d;
            float ad = fabsf(d);
            sum_d1_abs += ad;
            if (ad > max_d1_abs) max_d1_abs = ad;
        }
        float mean_d1 = sum_d1 / 63.0f;
        float var_d1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float diff = d1[j] - mean_d1;
            var_d1 += diff * diff;
        }
        float std_d1 = sqrtf(var_d1 / 63.0f);

        // second differences
        float max_d2_abs = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d2 = d1[j+1] - d1[j];
            float ad2 = fabsf(d2);
            if (ad2 > max_d2_abs) max_d2_abs = ad2;
        }

        // zero crossings of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            if (d1[j] * d1[j+1] < 0.0f) zc++;
        }

        // segment means
        float seg_mean[4] = {0};
        for (int s = 0; s < 4; s++) {
            float ssum = 0.0f;
            for (int j = 0; j < 16; j++) ssum += (float)xi[s*16 + j];
            seg_mean[s] = ssum / 16.0f;
        }
        float half_diff = (seg_mean[0] + seg_mean[1]) / 2.0f - (seg_mean[2] + seg_mean[3]) / 2.0f;

        // pack features
        feat[0] = mean_all;
        feat[1] = std_all;
        feat[2] = maxv;
        feat[3] = minv;
        feat[4] = maxv - minv;
        feat[5] = mean_d1;
        feat[6] = std_d1;
        feat[7] = max_d1_abs;
        feat[8] = sum_d1_abs / 63.0f;
        feat[9] = max_d2_abs;
        feat[10] = (float)zc;
        feat[11] = seg_mean[0];
        feat[12] = seg_mean[1];
        feat[13] = seg_mean[2];
        feat[14] = seg_mean[3];
        feat[15] = half_diff;

        // normalize and classify
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < F; f++) {
            float val = (feat[f] - mean[f]) / std[f];
            for (int c = 0; c < C; c++) score[c] += val * W[(long)f * C + c];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```