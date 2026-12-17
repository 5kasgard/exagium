```hypothesis
Family: label-tsfeat (time-series feature linear). Anomalies in noisy sinusoids (spikes, level shifts, frequency changes) produce distinctive signatures in temporal derivatives and autocorrelation that per-sample linear models miss. A linear classifier on 14 hand-crafted features (statistics of value, 1st/2nd differences, autocorrelations at lags 1/2/4, zero-crossing rate, half-window contrasts) captures these with ~800 ops/item vs label-linear's ~128 but should win on accuracy. Failure: dev accuracy ≤ label-linear.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    n = X_bytes.shape[0]
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    ds = X[:, 1:] - X[:, :-1]
    d2s = ds[:, 1:] - ds[:, :-1]

    feats = []
    feats.append(X.mean(axis=1))
    feats.append(X.std(axis=1))
    feats.append(np.abs(ds).mean(axis=1))
    feats.append(ds.std(axis=1))
    feats.append(np.abs(ds).max(axis=1))
    feats.append(np.abs(d2s).mean(axis=1))
    feats.append(d2s.std(axis=1))
    feats.append(np.abs(d2s).max(axis=1))

    x_sq_sum = (X * X).sum(axis=1)
    acf1 = (X[:, :-1] * X[:, 1:]).sum(axis=1) / (x_sq_sum + 1e-8)
    feats.append(acf1)
    acf2 = (X[:, :-2] * X[:, 2:]).sum(axis=1) / (x_sq_sum + 1e-8)
    feats.append(acf2)
    acf4 = (X[:, :-4] * X[:, 4:]).sum(axis=1) / (x_sq_sum + 1e-8)
    feats.append(acf4)

    zcr = ((X[:, :-1] * X[:, 1:]) < 0).sum(axis=1).astype(np.float32) / 63.0
    feats.append(zcr)

    half = 32
    mean_diff = X[:, :half].mean(axis=1) - X[:, half:].mean(axis=1)
    feats.append(mean_diff)
    std_diff = X[:, :half].std(axis=1) - X[:, half:].std(axis=1)
    feats.append(std_diff)

    return np.stack(feats, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    F = extract_features(X_bytes)
    n, d = F.shape
    assert d == 14

    rng = np.random.default_rng(SEED)
    feat_mean = F.mean(axis=0).astype("<f4")
    feat_std = F.std(axis=0).astype("<f4")
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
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
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<3i", 0x54534631, d, C)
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
    if (nw < 12 || hd[0] != 0x54534631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 14 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 12 + 4L * (d + d + d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + d;
    const float *W = feat_std + d;
    const float *b = W + d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float features[14];
    float z[14];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float s[64];
        for (int j = 0; j < 64; j++) s[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += s[j];
        features[0] = sum / 64.0f;

        float sum_sq = 0.0f;
        for (int j = 0; j < 64; j++) { float diff = s[j] - features[0]; sum_sq += diff * diff; }
        features[1] = sqrtf(sum_sq / 64.0f);

        float ds[63];
        for (int j = 0; j < 63; j++) ds[j] = s[j+1] - s[j];

        float sum_abs_ds = 0.0f;
        for (int j = 0; j < 63; j++) sum_abs_ds += fabsf(ds[j]);
        features[2] = sum_abs_ds / 63.0f;

        float mean_ds = 0.0f;
        for (int j = 0; j < 63; j++) mean_ds += ds[j];
        mean_ds /= 63.0f;
        float var_ds = 0.0f;
        for (int j = 0; j < 63; j++) { float diff = ds[j] - mean_ds; var_ds += diff * diff; }
        features[3] = sqrtf(var_ds / 63.0f);

        float max_abs_ds = 0.0f;
        for (int j = 0; j < 63; j++) { float a = fabsf(ds[j]); if (a > max_abs_ds) max_abs_ds = a; }
        features[4] = max_abs_ds;

        float d2s[62];
        for (int j = 0; j < 62; j++) d2s[j] = ds[j+1] - ds[j];

        float sum_abs_d2s = 0.0f;
        for (int j = 0; j < 62; j++) sum_abs_d2s += fabsf(d2s[j]);
        features[5] = sum_abs_d2s / 62.0f;

        float mean_d2s = 0.0f;
        for (int j = 0; j < 62; j++) mean_d2s += d2s[j];
        mean_d2s /= 62.0f;
        float var_d2s = 0.0f;
        for (int j = 0; j < 62; j++) { float diff = d2s[j] - mean_d2s; var_d2s += diff * diff; }
        features[6] = sqrtf(var_d2s / 62.0f);

        float max_abs_d2s = 0.0f;
        for (int j = 0; j < 62; j++) { float a = fabsf(d2s[j]); if (a > max_abs_d2s) max_abs_d2s = a; }
        features[7] = max_abs_d2s;

        float acf_num1 = 0.0f, acf_den = 0.0f;
        for (int j = 0; j < 63; j++) acf_num1 += s[j] * s[j+1];
        for (int j = 0; j < 64; j++) acf_den += s[j] * s[j];
        features[8] = (acf_den > 1e-8f) ? acf_num1 / acf_den : 0.0f;

        float acf_num2 = 0.0f;
        for (int j = 0; j < 62; j++) acf_num2 += s[j] * s[j+2];
        features[9] = (acf_den > 1e-8f) ? acf_num2 / acf_den : 0.0f;

        float acf_num4 = 0.0f;
        for (int j = 0; j < 60; j++) acf_num4 += s[j] * s[j+4];
        features[10] = (acf_den > 1e-8f) ? acf_num4 / acf_den : 0.0f;

        int zcr_count = 0;
        for (int j = 0; j < 63; j++) if (s[j] * s[j+1] < 0.0f) zcr_count++;
        features[11] = zcr_count / 63.0f;

        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += s[j];
        for (int j = 32; j < 64; j++) sum_second += s[j];
        features[12] = sum_first / 32.0f - sum_second / 32.0f;

        float mean_first = sum_first / 32.0f;
        float mean_second = sum_second / 32.0f;
        float var_first = 0.0f, var_second = 0.0f;
        for (int j = 0; j < 32; j++) { float diff = s[j] - mean_first; var_first += diff * diff; }
        for (int j = 32; j < 64; j++) { float diff = s[j] - mean_second; var_second += diff * diff; }
        features[13] = sqrtf(var_first / 32.0f) - sqrtf(var_second / 32.0f);

        for (int f = 0; f < 14; f++) z[f] = (features[f] - feat_mean[f]) / feat_std[f];

        for (int c = 0; c < 2; c++) {
            float acc = b[c];
            for (int f = 0; f < 14; f++) acc += z[f] * W[f * 2 + c];
            scores[c] = acc;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```