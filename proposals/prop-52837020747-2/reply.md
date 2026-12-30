```hypothesis
Family: label-temporal-linear. Handcrafted temporal features (mean, std, max |diff1|, max |diff2|, diff1 energy, zero-crossings, range, skewness) capture spike, level-shift, and frequency-change anomalies in sinusoids better than per-byte independent features. A logistic regression on these 8 features should beat label-linear accuracy with far fewer FLOPs (single pass over 64 bytes + 8x2 dot product). Failure: if dev accuracy <= label-linear or inference cost > label-linear.
```

```python
"""label-temporal-linear: temporal features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x54454D31, d, F, C; float32 feat_mean[F], feat_std[F], W[F][C], b[C]."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 8  # number of handcrafted features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    x = X.astype(np.float32) / 255.0 * 8.0 - 4.0  # reverse quantization approx
    n, d = x.shape
    feats = np.zeros((n, F), dtype=np.float32)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # first diff
    diff1 = x[:, 1:] - x[:, :-1]
    # 2: max |diff1|
    feats[:, 2] = np.abs(diff1).max(axis=1)
    # second diff
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    # 3: max |diff2|
    feats[:, 3] = np.abs(diff2).max(axis=1)
    # 4: diff1 energy (sum of squares)
    feats[:, 4] = (diff1 ** 2).sum(axis=1)
    # 5: zero crossings of demeaned signal
    x_dm = x - x.mean(axis=1, keepdims=True)
    signs = np.sign(x_dm)
    zero_cross = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1)
    feats[:, 5] = zero_cross.astype(np.float32)
    # 6: range (max - min)
    feats[:, 6] = x.max(axis=1) - x.min(axis=1)
    # 7: skewness (approx)
    mu = feats[:, 0:1]
    sd = feats[:, 1:2] + 1e-8
    feats[:, 7] = ((x - mu) ** 3).mean(axis=1) / (sd ** 3)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    Z = extract_features(X)  # (n, F)
    n, f = Z.shape
    assert f == F

    # Standardize features using training set
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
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

    # Pack weights: magic, d, F, C; then feat_mean[F], feat_std[F], W[F][C], b[C]
    hdr = struct.pack("<4i", 0x54454D31, X.shape[1], F, C)
    out = hdr + feat_mean.tobytes() + feat_std.tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-temporal-linear inference: ./infer weights.bin in.rec N
 * Computes 8 temporal features per 64-byte window, standardizes, linear classify. */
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
    if (nw < 16 || hd[0] != 0x54454D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Convert to float in [-4,4] */
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = xi[j] / 255.0f * 8.0f - 4.0f;

        /* Feature 0: mean */
        float sum = 0.0f;
        for (int j = 0; j < d; j++) sum += xf[j];
        feat[0] = sum / d;

        /* Feature 1: std */
        float var = 0.0f;
        for (int j = 0; j < d; j++) { float diff = xf[j] - feat[0]; var += diff * diff; }
        feat[1] = sqrtf(var / d);

        /* First differences */
        float diff1[63];
        float max_abs_diff1 = 0.0f, diff1_energy = 0.0f;
        for (int j = 0; j < 63; j++) {
            diff1[j] = xf[j+1] - xf[j];
            float ad = fabsf(diff1[j]);
            if (ad > max_abs_diff1) max_abs_diff1 = ad;
            diff1_energy += diff1[j] * diff1[j];
        }
        feat[2] = max_abs_diff1;
        feat[4] = diff1_energy;

        /* Second differences */
        float max_abs_diff2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d2 = diff1[j+1] - diff1[j];
            float ad = fabsf(d2);
            if (ad > max_abs_diff2) max_abs_diff2 = ad;
        }
        feat[3] = max_abs_diff2;

        /* Feature 5: zero crossings of demeaned signal */
        int zero_cross = 0;
        float prev_sign = (xf[0] - feat[0]) >= 0 ? 1.0f : -1.0f;
        for (int j = 1; j < d; j++) {
            float cur_sign = (xf[j] - feat[0]) >= 0 ? 1.0f : -1.0f;
            if (cur_sign != prev_sign) zero_cross++;
            prev_sign = cur_sign;
        }
        feat[5] = (float)zero_cross;

        /* Feature 6: range */
        float minv = xf[0], maxv = xf[0];
        for (int j = 1; j < d; j++) {
            if (xf[j] < minv) minv = xf[j];
            if (xf[j] > maxv) maxv = xf[j];
        }
        feat[6] = maxv - minv;

        /* Feature 7: skewness */
        float skew_sum = 0.0f;
        float sd = feat[1] + 1e-8f;
        for (int j = 0; j < d; j++) {
            float diff = (xf[j] - feat[0]) / sd;
            skew_sum += diff * diff * diff;
        }
        feat[7] = skew_sum / d;

        /* Standardize */
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];

        /* Linear classification */
        for (int c = 0; c < C; c++) {
            logits[c] = b[c];
            for (int f = 0; f < F; f++) logits[c] += feat[f] * W[f * C + c];
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```