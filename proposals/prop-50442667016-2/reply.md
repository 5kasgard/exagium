```hypothesis
Family: label-temporal (logistic regression on 16 handcrafted temporal features).
Why: The anomalies (spikes, level shifts, frequency changes) produce clear signatures in differences, zero-crossings, autocorrelations, and block means that a per-byte linear model cannot capture. A small fixed feature set keeps inference fast (O(64) integer/float ops) while extracting the relevant temporal structure.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or instructions/item > 2× label-linear.
```

```python
"""label-temporal: logistic regression on 16 temporal features for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (float32): mean, std, min, max, mean_diff, std_diff, max_abs_diff,
zero_crossings (demeaned), autocorr_1..4, block_means (4 blocks of 16).
Exported: magic 0x54454D50, F=16, C, feat_mean[F], feat_std[F], W[C][F], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 16  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8 -> (n, F) float32
    n = X.shape[0]
    x = X.astype(np.float32)
    feats = np.zeros((n, F), dtype=np.float32)
    # 0: mean, 1: std, 2: min, 3: max
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    feats[:, 2] = x.min(axis=1)
    feats[:, 3] = x.max(axis=1)
    # differences
    diff = x[:, 1:] - x[:, :-1]  # (n, 63)
    feats[:, 4] = diff.mean(axis=1)
    feats[:, 5] = diff.std(axis=1)
    feats[:, 6] = np.abs(diff).max(axis=1)
    # zero crossings of demeaned signal
    x_dm = x - feats[:, 0:1]
    signs = np.sign(x_dm)
    zc = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1)
    feats[:, 7] = zc.astype(np.float32)
    # autocorrelations lag 1..4
    var = feats[:, 1] ** 2 + 1e-8
    for lag in range(1, 5):
        num = (x_dm[:, :-lag] * x_dm[:, lag:]).sum(axis=1)
        feats[:, 7 + lag] = num / (var * (64 - lag))
    # block means (4 blocks of 16)
    for b in range(4):
        feats[:, 12 + b] = x[:, b*16:(b+1)*16].mean(axis=1)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    Z = extract_features(X)  # (n, F) float32
    # standardize features
    f_mean = Z.mean(axis=0).astype(np.float32)
    f_std = Z.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std

    n, k = Z.shape
    assert k == F
    # logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, F, C, f_mean[F], f_std[F], W[F*C], b[C]
    out = struct.pack("<3i", 0x54454D50, F, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-temporal infer: ./infer weights.bin in.rec N
 * Computes 16 temporal features per 64-byte window, standardizes, applies logistic regression. */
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
    if (nw < 12 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 16 || C != 2 || nw != 12 + 4L * (F + F + F * C + C)) {
        fprintf(stderr, "bad weights size or dims\n"); return 3;
    }
    const float *f_mean = (const float *)(hd + 3);
    const float *f_std = f_mean + F;
    const float *W = f_std + F;
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 0: mean
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;
        feat[0] = mean;

        // 1: std, 2: min, 3: max
        float var = 0.0f, mn = xf[0], mx = xf[0];
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean;
            var += d * d;
            if (xf[j] < mn) mn = xf[j];
            if (xf[j] > mx) mx = xf[j];
        }
        feat[1] = sqrtf(var / 64.0f);
        feat[2] = mn;
        feat[3] = mx;

        // differences
        float diff_sum = 0.0f, diff_var = 0.0f, max_abs_diff = 0.0f;
        float diffs[63];
        for (int j = 0; j < 63; j++) {
            float d = xf[j+1] - xf[j];
            diffs[j] = d;
            diff_sum += d;
            float ad = fabsf(d);
            if (ad > max_abs_diff) max_abs_diff = ad;
        }
        float mean_diff = diff_sum / 63.0f;
        for (int j = 0; j < 63; j++) {
            float d = diffs[j] - mean_diff;
            diff_var += d * d;
        }
        feat[4] = mean_diff;
        feat[5] = sqrtf(diff_var / 63.0f);
        feat[6] = max_abs_diff;

        // zero crossings of demeaned signal
        int zc = 0;
        float prev = xf[0] - mean;
        for (int j = 1; j < 64; j++) {
            float cur = xf[j] - mean;
            if (prev * cur < 0.0f) zc++;
            prev = cur;
        }
        feat[7] = (float)zc;

        // autocorrelations lag 1..4
        float denom = var + 1e-8f;
        for (int lag = 1; lag <= 4; lag++) {
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) {
                num += (xf[j] - mean) * (xf[j+lag] - mean);
            }
            feat[7 + lag] = num / (denom * (64 - lag));
        }

        // block means (4 blocks of 16)
        for (int b = 0; b < 4; b++) {
            float sum = 0.0f;
            for (int j = 0; j < 16; j++) sum += xf[b*16 + j];
            feat[12 + b] = sum / 16.0f;
        }

        // standardize
        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - f_mean[f]) / f_std[f];
        }

        // scores
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < F; f++) s += feat[f] * W[f * C + c];
            scores[c] = s;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```