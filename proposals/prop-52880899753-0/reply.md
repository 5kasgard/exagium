```hypothesis
Family: label-diff (difference-based anomaly detector). The anomalies (spikes, level shifts, frequency changes) manifest as distinct patterns in first and second differences of the sinusoid samples. A logistic regression on 6 robust difference statistics (mean, std, max abs of 1st diff; max abs of 2nd diff; mean abs 1st diff; zero-crossing rate) captures these patterns with minimal computation. This should beat label-linear (0.9695) by exploiting temporal structure while staying extremely fast (~2000 instructions/item). Failure mode: if anomalies are too subtle for these statistics, accuracy drops below 0.97.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 0.1, 1e-4, 256, 2000
MAGIC = 0x44494646  # "DIFF"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):
    """X: (n, 64) uint8 -> (n, 6) float32 features"""
    n = X.shape[0]
    # Scale bytes to approximate original signal range (differences scale linearly)
    Xf = X.astype(np.float32) * (8.0 / 255.0)
    d1 = Xf[:, 1:] - Xf[:, :-1]           # (n, 63)
    d2 = d1[:, 1:] - d1[:, :-1]           # (n, 62)

    feats = np.empty((n, 6), dtype=np.float32)
    feats[:, 0] = d1.mean(axis=1)                    # mean 1st diff
    feats[:, 1] = d1.std(axis=1)                     # std 1st diff
    feats[:, 2] = np.abs(d1).max(axis=1)             # max |1st diff|
    feats[:, 3] = np.abs(d2).max(axis=1)             # max |2nd diff|
    feats[:, 4] = np.abs(d1).mean(axis=1)            # mean |1st diff|
    zc = ((d1[:, :-1] * d1[:, 1:]) < 0).sum(axis=1)  # zero crossings
    feats[:, 5] = zc.astype(np.float32) / 61.0       # zero-crossing rate
    return feats


def train_logreg(X, y, rng, steps):
    """Train logistic regression with Adam, return (W, b)"""
    n, d = X.shape
    W = rng.normal(0, 0.01, d).astype(np.float32)
    b = np.float32(0.0)
    mW, vW = np.zeros(d, np.float32), np.zeros(d, np.float32)
    mb, vb = np.float32(0.0), np.float32(0.0)
    t = 0
    for _ in range(steps):
        idx = rng.permutation(n)
        for s in range(0, n, BATCH):
            bidx = idx[s:s + BATCH]
            x, yy = X[bidx], y[bidx]
            logits = x @ W + b
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = p - yy
            gW = (x.T @ grad) / len(bidx) + L2 * W
            gb = grad.mean()
            t += 1
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW * gW
            W -= LR * (mW / (1 - 0.9**t)) / (np.sqrt(vW / (1 - 0.999**t)) + 1e-8)
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            b -= LR * (mb / (1 - 0.9**t)) / (np.sqrt(vb / (1 - 0.999**t)) + 1e-8)
    return W, b


def find_best_threshold(logits, y):
    """Scan thresholds on logits to maximize accuracy"""
    best_acc, best_t = 0.0, 0.0
    for t in np.linspace(-3, 3, 601):
        pred = (logits > t).astype(np.int64)
        acc = (pred == y).mean()
        if acc > best_acc:
            best_acc, best_t = acc, t
    return np.float32(best_t)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = n * 4 // 5  # last 20% for tuning

    feats = compute_features(X)
    mean = feats[:split].mean(axis=0)
    std = feats[:split].std(axis=0) + 1e-8
    feats_norm = (feats - mean) / std

    # Phase 1: train on first 80%, find best threshold on last 20%
    rng = np.random.default_rng(SEED)
    W1, b1 = train_logreg(feats_norm[:split], y[:split], rng, math.ceil(EPOCHS * split / n))
    val_logits = feats_norm[split:] @ W1 + b1
    threshold = find_best_threshold(val_logits, y[split:])

    # Phase 2: retrain on all data with same seed (deterministic)
    rng = np.random.default_rng(SEED)
    W, b = train_logreg(feats_norm, y, rng, EPOCHS)

    # Write weights: magic, version, n_feat, mean[6], std[6], W[6], b, threshold
    out = struct.pack("<3i", MAGIC, 1, 6)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += struct.pack("<ff", b, threshold)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-diff inference: ./infer weights.bin in.rec N
 * Computes 6 difference-based features per 64-byte window, normalizes, applies logistic regression. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x44494646 || hd[1] != 1 || hd[2] != 6) {
        fprintf(stderr, "bad weights header\n"); return 3; }
    if (nw != 12 + 6 * 4 * 4 + 4 + 4) {  // magic,ver,n_feat + mean[6]+std[6]+W[6]+b+thr
        fprintf(stderr, "bad weights size %ld\n", nw); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std  = mean + 6;
    const float *W    = std + 6;
    const float b     = W[6];
    const float thr   = W[7];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[6], xf[64], d1[63], d2[62];
    const float scale = 8.0f / 255.0f;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert bytes to scaled floats
        for (int j = 0; j < 64; j++) xf[j] = xi[j] * scale;

        // 1st differences
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        // 2nd differences
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];

        // Features
        float sum_d1 = 0, sum_abs_d1 = 0, max_abs_d1 = 0, max_abs_d2 = 0, sum_sq_d1 = 0;
        for (int j = 0; j < 63; j++) {
            float v = d1[j], av = fabsf(v);
            sum_d1 += v; sum_abs_d1 += av; sum_sq_d1 += v * v;
            if (av > max_abs_d1) max_abs_d1 = av;
        }
        for (int j = 0; j < 62; j++) {
            float av = fabsf(d2[j]);
            if (av > max_abs_d2) max_abs_d2 = av;
        }
        float mean_d1 = sum_d1 / 63.0f;
        float std_d1 = sqrtf(fmaxf(0.0f, sum_sq_d1 / 63.0f - mean_d1 * mean_d1));
        feats[0] = mean_d1;
        feats[1] = std_d1;
        feats[2] = max_abs_d1;
        feats[3] = max_abs_d2;
        feats[4] = sum_abs_d1 / 63.0f;
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0) zc++;
        feats[5] = zc / 61.0f;

        // Normalize and score
        float logit = b;
        for (int f = 0; f < 6; f++) logit += ((feats[f] - mean[f]) / std[f]) * W[f];

        unsigned char pred = (logit > thr) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```