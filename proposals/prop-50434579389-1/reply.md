```hypothesis
Family: label-acf (Autocorrelation Features + Linear). Anomalies are temporal: spikes (large diff), level shifts (mean change), frequency changes (autocorrelation structure). 16 handcrafted features (mean, std, max/mean abs diff, zero-crossing rate, ACF lags 1-8, high-freq energy, skew, kurtosis) capture these; linear head is tiny (212 B weights) and fast. Fails if anomalies need higher-order interactions beyond these statistics.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    Xf = (X.astype(np.float32) - 127.5) / 127.5
    f[:, 0] = Xf.mean(axis=1)
    f[:, 1] = Xf.std(axis=1)
    diff = Xf[:, 1:] - Xf[:, :-1]
    abs_diff = np.abs(diff)
    f[:, 2] = abs_diff.max(axis=1)
    f[:, 3] = abs_diff.mean(axis=1)
    sign_change = (diff[:, :-1] * diff[:, 1:]) < 0
    f[:, 4] = sign_change.mean(axis=1)
    x_sq_sum = (Xf * Xf).sum(axis=1)
    for lag in range(1, 9):
        prod = (Xf[:, :-lag] * Xf[:, lag:]).sum(axis=1)
        f[:, 4 + lag] = prod / (x_sq_sum + 1e-8)
    f[:, 13] = (diff * diff).sum(axis=1)
    centered = Xf - f[:, 0:1]
    m2 = (centered ** 2).mean(axis=1)
    m3 = (centered ** 3).mean(axis=1)
    m4 = (centered ** 4).mean(axis=1)
    f[:, 14] = m3 / (m2 ** 1.5 + 1e-8)
    f[:, 15] = m4 / (m2 ** 2 + 1e-8) - 3.0
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    F = compute_features(X_bytes)
    n, k = F.shape
    assert k == N_FEAT

    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = sg(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<3i", 0x41434631, N_FEAT, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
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

static void compute_features(const unsigned char *x, float *feat) {
    float f[64];
    for (int i = 0; i < 64; i++) f[i] = (x[i] - 127.5f) / 127.5f;
    float mean = 0;
    for (int i = 0; i < 64; i++) mean += f[i];
    mean /= 64.0f;
    feat[0] = mean;
    float var = 0;
    for (int i = 0; i < 64; i++) {
        float d = f[i] - mean;
        var += d * d;
    }
    var /= 64.0f;
    feat[1] = sqrtf(var + 1e-8f);
    float diff[63], abs_diff[63];
    for (int i = 0; i < 63; i++) {
        diff[i] = f[i+1] - f[i];
        abs_diff[i] = fabsf(diff[i]);
    }
    float max_ad = 0, mean_ad = 0;
    for (int i = 0; i < 63; i++) {
        if (abs_diff[i] > max_ad) max_ad = abs_diff[i];
        mean_ad += abs_diff[i];
    }
    feat[2] = max_ad;
    feat[3] = mean_ad / 63.0f;
    int zc = 0;
    for (int i = 0; i < 62; i++) if (diff[i] * diff[i+1] < 0) zc++;
    feat[4] = zc / 62.0f;
    float x_sq_sum = 0;
    for (int i = 0; i < 64; i++) x_sq_sum += f[i] * f[i];
    for (int lag = 1; lag <= 8; lag++) {
        float prod = 0;
        for (int i = 0; i < 64 - lag; i++) prod += f[i] * f[i + lag];
        feat[4 + lag] = prod / (x_sq_sum + 1e-8f);
    }
    float hf = 0;
    for (int i = 0; i < 63; i++) hf += diff[i] * diff[i];
    feat[13] = hf;
    float m3 = 0;
    for (int i = 0; i < 64; i++) {
        float d = f[i] - mean;
        m3 += d * d * d;
    }
    m3 /= 64.0f;
    feat[14] = m3 / (var * sqrtf(var) + 1e-8f);
    float m4 = 0;
    for (int i = 0; i < 64; i++) {
        float d = f[i] - mean;
        float d2 = d * d;
        m4 += d2 * d2;
    }
    m4 /= 64.0f;
    feat[15] = m4 / (var * var + 1e-8f) - 3.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x41434631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + (long)n_feat * 4 * 2 + (long)n_feat * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    float *f_mean = (float *)(hd + 3);
    float *f_std = f_mean + n_feat;
    float *W = f_std + n_feat;
    float *b = W + (long)n_feat * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < n_feat; j++) {
            float z = (feat[j] - f_mean[j]) / f_std[j];
            for (int c = 0; c < C; c++) scores[c] += z * W[(long)j * C + c];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```