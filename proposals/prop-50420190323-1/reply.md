```hypothesis
Family: label-tsfeat (time-series feature logistic regression).
Why: Anomalies (spikes, level shifts, frequency changes) manifest in global temporal statistics (max diff, zero-crossings, autocorrelation) rather than fixed positions. A 10-feature logistic regression captures these with 180 B weights vs 16 KB for label-linear, so it should generalize better from 4k samples and infer faster. Failure mode: if anomalies always occur at fixed indices, per-position weights (label-linear) would win.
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
    n, d = X_bytes.shape
    assert d == 64
    X = X_bytes.astype(np.float32) / 255.0 * 8.0 - 4.0
    feats = np.zeros((n, 10), dtype=np.float32)
    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)
    feats[:, 2] = X.max(axis=1)
    feats[:, 3] = X.min(axis=1)
    diff1 = X[:, 1:] - X[:, :-1]
    abs_diff1 = np.abs(diff1)
    feats[:, 4] = abs_diff1.mean(axis=1)
    feats[:, 5] = abs_diff1.max(axis=1)
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    feats[:, 6] = np.abs(diff2).mean(axis=1)
    Xc = X - X.mean(axis=1, keepdims=True)
    feats[:, 7] = ((Xc[:, :-1] * Xc[:, 1:]) < 0).sum(axis=1) / 63.0
    den = (Xc * Xc).sum(axis=1)
    feats[:, 8] = (Xc[:, :-1] * Xc[:, 1:]).sum(axis=1) / (den + 1e-8)
    feats[:, 9] = (Xc[:, :-2] * Xc[:, 2:]).sum(axis=1) / (den + 1e-8)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    for t in card["input"]["types"]:
        assert t == "ordinal"
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    Z = extract_features(X_bytes)
    F = Z.shape[1]
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z_norm = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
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

    magic = 0x54534654
    out = struct.pack("<3i", magic, F, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x54534654) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C != 2 || F != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L*F + 4L*F + 4L*F*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *feat_mean = (float *)(hd + 3);
    float *feat_std = feat_mean + F;
    float *W = feat_std + F;
    float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[10];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float X[64];
        for (int j = 0; j < 64; j++) X[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += X[j];
        float mean = sum / 64.0f;
        feats[0] = mean;

        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = X[j] - mean; var += d*d; }
        feats[1] = sqrtf(var / 64.0f);

        float maxv = X[0], minv = X[0];
        for (int j = 1; j < 64; j++) {
            if (X[j] > maxv) maxv = X[j];
            if (X[j] < minv) minv = X[j];
        }
        feats[2] = maxv; feats[3] = minv;

        float diff1[63], abs_diff1_sum = 0.0f, abs_diff1_max = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = X[j+1] - X[j];
            diff1[j] = d;
            float ad = fabsf(d);
            abs_diff1_sum += ad;
            if (ad > abs_diff1_max) abs_diff1_max = ad;
        }
        feats[4] = abs_diff1_sum / 63.0f;
        feats[5] = abs_diff1_max;

        float abs_diff2_sum = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = diff1[j+1] - diff1[j];
            abs_diff2_sum += fabsf(d);
        }
        feats[6] = abs_diff2_sum / 62.0f;

        float zero_cross = 0.0f;
        for (int j = 0; j < 63; j++) {
            float a = X[j] - mean, b = X[j+1] - mean;
            if (a * b < 0.0f) zero_cross += 1.0f;
        }
        feats[7] = zero_cross / 63.0f;

        float num1 = 0.0f, num2 = 0.0f, den = 0.0f;
        for (int j = 0; j < 64; j++) {
            float c = X[j] - mean;
            den += c * c;
        }
        for (int j = 0; j < 63; j++) num1 += (X[j] - mean) * (X[j+1] - mean);
        for (int j = 0; j < 62; j++) num2 += (X[j] - mean) * (X[j+2] - mean);
        feats[8] = num1 / (den + 1e-8f);
        feats[9] = num2 / (den + 1e-8f);

        for (int f = 0; f < F; f++) feats[f] = (feats[f] - feat_mean[f]) / feat_std[f];

        for (int c = 0; c < C; c++) {
            scores[c] = b[c];
            for (int f = 0; f < F; f++) scores[c] += feats[f] * W[(long)f * C + c];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```