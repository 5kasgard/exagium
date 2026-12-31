```hypothesis
Family: anomstat (statistical features + linear classifier). The signal is a noisy sinusoid; anomalies are spikes, level shifts, or frequency changes. Handcrafted temporal statistics (mean, variance, differences, autocorrelations) capture these efficiently. A 14-feature linear model should beat label-linear's per-byte independence (0.9695) and approach anofeat/featlog (0.979-0.981) at far lower inference cost (~700 ops/item). Failure: accuracy ≤0.97 or instructions >5000.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # "ANOM"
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
    # Pass 1: mean, std, min, max
    mean = x.mean(axis=1)
    std = x.std(axis=1)
    f[:, 0] = mean
    f[:, 1] = std
    f[:, 2] = x.min(axis=1)
    f[:, 3] = x.max(axis=1)
    # Differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    d2 = d1[:, 1:] - d1[:, :-1]  # (n, 62)
    ad1 = np.abs(d1)
    ad2 = np.abs(d2)
    f[:, 4] = ad1.mean(axis=1)
    f[:, 5] = d1.std(axis=1)
    f[:, 6] = ad1.max(axis=1)
    f[:, 7] = ad2.mean(axis=1)
    f[:, 8] = d2.std(axis=1)
    f[:, 9] = ad2.max(axis=1)
    # Autocorrelations (centered)
    xc = x - mean[:, None]
    var = (xc * xc).sum(axis=1) + 1e-8
    f[:, 10] = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / var
    f[:, 11] = (xc[:, :-2] * xc[:, 2:]).sum(axis=1) / var
    # Zero-crossing rate of d1
    zc = ((d1[:, :-1] * d1[:, 1:]) < 0).sum(axis=1).astype(np.float32) / 62.0
    f[:, 12] = zc
    # High-frequency energy (sum of squared second differences)
    f[:, 13] = (d2 * d2).sum(axis=1) / 62.0
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Z = extract_features(X).astype(np.float32)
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
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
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
    if (nw < 12 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], C = hd[2];
    if (nfeat != 14 || C != 2 || nw != 12 + 4L * ((long)nfeat * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 3);
    const float *b = W + (long)nfeat * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[14];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float sum = 0.0f, sum_sq = 0.0f;
        float minv = 255.0f, maxv = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v; sum_sq += v * v;
            if (v < minv) minv = v; if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float var = sum_sq / 64.0f - mean * mean;
        if (var < 0) var = 0;
        float std = sqrtf(var);
        feat[0] = mean; feat[1] = std; feat[2] = minv; feat[3] = maxv;
        float d1[63], d2[62];
        for (int j = 0; j < 63; j++) d1[j] = (float)xi[j + 1] - (float)xi[j];
        for (int j = 0; j < 62; j++) d2[j] = d1[j + 1] - d1[j];
        float sum_ad1 = 0, sum_d1 = 0, sum_d1_sq = 0, max_ad1 = 0;
        for (int j = 0; j < 63; j++) {
            float ad = fabsf(d1[j]);
            sum_ad1 += ad; sum_d1 += d1[j]; sum_d1_sq += d1[j] * d1[j];
            if (ad > max_ad1) max_ad1 = ad;
        }
        float mean_d1 = sum_d1 / 63.0f;
        float var_d1 = sum_d1_sq / 63.0f - mean_d1 * mean_d1;
        if (var_d1 < 0) var_d1 = 0;
        feat[4] = sum_ad1 / 63.0f; feat[5] = sqrtf(var_d1); feat[6] = max_ad1;
        float sum_ad2 = 0, sum_d2 = 0, sum_d2_sq = 0, max_ad2 = 0, sum_d2_sq_raw = 0;
        for (int j = 0; j < 62; j++) {
            float ad = fabsf(d2[j]);
            sum_ad2 += ad; sum_d2 += d2[j]; sum_d2_sq += d2[j] * d2[j];
            sum_d2_sq_raw += d2[j] * d2[j];
            if (ad > max_ad2) max_ad2 = ad;
        }
        float mean_d2 = sum_d2 / 62.0f;
        float var_d2 = sum_d2_sq / 62.0f - mean_d2 * mean_d2;
        if (var_d2 < 0) var_d2 = 0;
        feat[7] = sum_ad2 / 62.0f; feat[8] = sqrtf(var_d2); feat[9] = max_ad2;
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = (float)xi[j] - mean;
        float num1 = 0, num2 = 0, den = 0;
        for (int j = 0; j < 64; j++) den += xc[j] * xc[j];
        for (int j = 0; j < 63; j++) num1 += xc[j] * xc[j + 1];
        for (int j = 0; j < 62; j++) num2 += xc[j] * xc[j + 2];
        feat[10] = (den > 0) ? num1 / den : 0;
        feat[11] = (den > 0) ? num2 / den : 0;
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j + 1] < 0) zc++;
        feat[12] = (float)zc / 62.0f;
        feat[13] = sum_d2_sq_raw / 62.0f;
        float score0 = b[0], score1 = b[1];
        for (int f = 0; f < 14; f++) {
            score0 += feat[f] * W[f * 2 + 0];
            score1 += feat[f] * W[f * 2 + 1];
        }
        unsigned char best = (score1 > score0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```