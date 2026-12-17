```hypothesis
Family: label-stat (statistical feature extractor + linear classifier).
Why: The anomalies (spike, level shift, frequency change) produce distinct signatures in simple statistics of the signal and its derivatives (mean, variance, max |diff|, zero-crossings, autocorrelation, half-window differences). A linear model on ~18 handcrafted features captures these with strong inductive bias, far fewer parameters than per-byte linear (18 vs 16K), so it should be more accurate and faster.
Failure: If dev accuracy ≤ label-linear or CPU cost/item ≥ label-linear.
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


def extract_features(X):
    """X: (n, 64) uint8. Returns (n, 18) float32 features."""
    n = X.shape[0]
    x = (X.astype(np.float32) - 127.5f) / 127.5f  # center to ~[-1,1]
    feats = []

    # Raw stats
    feats.append(x.mean(axis=1))
    feats.append(x.std(axis=1))
    feats.append(x.min(axis=1))
    feats.append(x.max(axis=1))

    # First differences
    dx = x[:, 1:] - x[:, :-1]
    feats.append(dx.mean(axis=1))
    feats.append(dx.std(axis=1))
    feats.append(dx.min(axis=1))
    feats.append(dx.max(axis=1))
    feats.append(np.abs(dx).max(axis=1))

    # Second differences
    d2x = dx[:, 1:] - dx[:, :-1]
    feats.append(d2x.mean(axis=1))
    feats.append(d2x.std(axis=1))
    feats.append(d2x.min(axis=1))
    feats.append(d2x.max(axis=1))
    feats.append(np.abs(d2x).max(axis=1))

    # Zero crossings of dx
    zc = ((dx[:, :-1] * dx[:, 1:]) < 0).sum(axis=1).astype(np.float32)
    feats.append(zc)

    # Autocorrelation lag 1
    x1 = x[:, :-1]
    x2 = x[:, 1:]
    x1m = x1.mean(axis=1, keepdims=True)
    x2m = x2.mean(axis=1, keepdims=True)
    num = ((x1 - x1m) * (x2 - x2m)).sum(axis=1)
    den = np.sqrt(((x1 - x1m)**2).sum(axis=1) * ((x2 - x2m)**2).sum(axis=1)) + 1e-8
    feats.append(num / den)

    # Half-window mean/std differences (level shift)
    mid = 32
    feats.append(x[:, :mid].mean(axis=1) - x[:, mid:].mean(axis=1))
    feats.append(x[:, :mid].std(axis=1) - x[:, mid:].std(axis=1))

    return np.stack(feats, axis=1).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    F = extract_features(X)
    n, nfeat = F.shape

    rng = np.random.default_rng(SEED)
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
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

    magic = 0x54415453  # "STAT" little-endian
    out = struct.pack("<3i", magic, nfeat, C)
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

static void extract_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (x[i] - 127.5f) / 127.5f;

    float sum = 0;
    for (int i = 0; i < 64; i++) sum += xf[i];
    feat[0] = sum / 64.0f;

    float var = 0;
    for (int i = 0; i < 64; i++) { float d = xf[i] - feat[0]; var += d * d; }
    feat[1] = sqrtf(var / 64.0f);

    float mn = xf[0], mx = xf[0];
    for (int i = 1; i < 64; i++) { if (xf[i] < mn) mn = xf[i]; if (xf[i] > mx) mx = xf[i]; }
    feat[2] = mn; feat[3] = mx;

    float dx[63];
    for (int i = 0; i < 63; i++) dx[i] = xf[i+1] - xf[i];

    sum = 0;
    for (int i = 0; i < 63; i++) sum += dx[i];
    feat[4] = sum / 63.0f;

    var = 0;
    for (int i = 0; i < 63; i++) { float d = dx[i] - feat[4]; var += d * d; }
    feat[5] = sqrtf(var / 63.0f);

    mn = dx[0]; mx = dx[0]; float max_abs = fabsf(dx[0]);
    for (int i = 1; i < 63; i++) {
        if (dx[i] < mn) mn = dx[i];
        if (dx[i] > mx) mx = dx[i];
        float a = fabsf(dx[i]); if (a > max_abs) max_abs = a;
    }
    feat[6] = mn; feat[7] = mx; feat[8] = max_abs;

    float d2x[62];
    for (int i = 0; i < 62; i++) d2x[i] = dx[i+1] - dx[i];

    sum = 0;
    for (int i = 0; i < 62; i++) sum += d2x[i];
    feat[9] = sum / 62.0f;

    var = 0;
    for (int i = 0; i < 62; i++) { float d = d2x[i] - feat[9]; var += d * d; }
    feat[10] = sqrtf(var / 62.0f);

    mn = d2x[0]; mx = d2x[0]; max_abs = fabsf(d2x[0]);
    for (int i = 1; i < 62; i++) {
        if (d2x[i] < mn) mn = d2x[i];
        if (d2x[i] > mx) mx = d2x[i];
        float a = fabsf(d2x[i]); if (a > max_abs) max_abs = a;
    }
    feat[11] = mn; feat[12] = mx; feat[13] = max_abs;

    int zc = 0;
    for (int i = 0; i < 62; i++) if (dx[i] * dx[i+1] < 0) zc++;
    feat[14] = (float)zc;

    float x1m = 0, x2m = 0;
    for (int i = 0; i < 63; i++) { x1m += xf[i]; x2m += xf[i+1]; }
    x1m /= 63.0f; x2m /= 63.0f;
    float num = 0, den1 = 0, den2 = 0;
    for (int i = 0; i < 63; i++) {
        float d1 = xf[i] - x1m;
        float d2 = xf[i+1] - x2m;
        num += d1 * d2;
        den1 += d1 * d1;
        den2 += d2 * d2;
    }
    feat[15] = num / (sqrtf(den1 * den2) + 1e-8f);

    float sum1 = 0, sum2 = 0;
    for (int i = 0; i < 32; i++) sum1 += xf[i];
    for (int i = 32; i < 64; i++) sum2 += xf[i];
    feat[16] = sum1/32.0f - sum2/32.0f;

    float mean1 = sum1/32.0f, mean2 = sum2/32.0f;
    float var1 = 0, var2 = 0;
    for (int i = 0; i < 32; i++) { float d = xf[i] - mean1; var1 += d * d; }
    for (int i = 32; i < 64; i++) { float d = xf[i] - mean2; var2 += d * d; }
    feat[17] = sqrtf(var1/32.0f) - sqrtf(var2/32.0f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);

    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54415453) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], C = hd[2];
    if (C != 2 || nfeat != 18) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 12 + 4L * nfeat * 2 + 4L * nfeat * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *feat_mean = (float *)(wb + 12);
    float *feat_std = feat_mean + nfeat;
    float *W = feat_std + nfeat;
    float *b = W + (long)nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[18], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        extract_features(xi, feat);

        for (int c = 0; c < C; c++) {
            scores[c] = b[c];
            for (int f = 0; f < nfeat; f++) {
                float z = (feat[f] - feat_mean[f]) / feat_std[f];
                scores[c] += z * W[(long)f * C + c];
            }
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```