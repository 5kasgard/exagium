```hypothesis
Family: label-featlinear (linear model on hand-crafted temporal features).
Why: The anomalies are temporal patterns (spikes, level shifts, frequency changes) that per-position linear models miss. Features like differences, autocorrelation, and zero-crossings directly capture these. A linear model on such features should exceed raw linear accuracy with minimal compute overhead.
Failure: If dev accuracy <= label-linear, the features don't help or the linear model is insufficient.
```

```python
"""label-featlinear: linear model on hand-crafted features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features: 64 raw, 63 1st diff, 62 2nd diff, mean, std, 3 autocorrs, zero-cross, max|diff|, max|diff2|, energy diff, energy diff2 = 199.
Exports: magic 0x46454C31, F, C, mean[F], std[F], W[F][C], b[C] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454C31  # "FEL1"
F = 199  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(x_bytes):
    """x_bytes: (64,) uint8 -> (F,) float32 features."""
    x = x_bytes.astype(np.float32) / 255.0 * 8.0 - 4.0  # dequantize to ~[-4,4]
    feats = np.empty(F, dtype=np.float32)
    # raw
    feats[0:64] = x
    # first differences
    diff = x[1:] - x[:-1]
    feats[64:127] = diff
    # second differences
    diff2 = diff[1:] - diff[:-1]
    feats[127:189] = diff2
    # mean, std
    mean = x.mean()
    std = x.std()
    feats[189] = mean
    feats[190] = std
    # autocorrelations lag 1,2,3
    x_energy = np.dot(x, x) + 1e-8
    for lag in range(1, 4):
        feats[190 + lag] = np.dot(x[:-lag], x[lag:]) / x_energy
    # zero-crossing count of diff
    feats[194] = np.sum(diff[:-1] * diff[1:] < 0).astype(np.float32)
    # max absolute differences
    feats[195] = np.max(np.abs(diff))
    feats[196] = np.max(np.abs(diff2))
    # energy
    feats[197] = np.dot(diff, diff)
    feats[198] = np.dot(diff2, diff2)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    X_bytes = np.stack([np.frombuffer(r, dtype=np.uint8) for r in train_recs])
    y = np.array([r[0] for r in key_recs], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # compute features
    X = np.empty((n, F), dtype=np.float32)
    for i in range(n):
        X[i] = compute_features(X_bytes[i])

    # standardize
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std

    rng = np.random.default_rng(SEED)
    # linear model: W[F, C], b[C]
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights.bin
    # magic, F, C, mean[F], std[F], W[F*C], b[C]
    out = struct.pack("<3I", MAGIC, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlinear infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0 or 1).
 * Weights format: magic 0x46454C31, uint32 F, uint32 C, float32 mean[F], std[F], W[F][C], b[C]. */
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

#define F 199
#define D 64

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wbuf;
    if (hd[0] != 0x46454C31) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t f = hd[1], C = hd[2];
    if (f != F || C != 2) { fprintf(stderr, "bad F or C\n"); return 3; }
    long expected = 12 + (long)F * 4 * 2 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wbuf + 12);
    const float *std = mean + F;
    const float *W = std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[F];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // dequantize
        float samples[D];
        for (int j = 0; j < D; j++) samples[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // raw
        for (int j = 0; j < D; j++) feat[j] = samples[j];
        // first diff
        float diff[D-1];
        for (int j = 0; j < D-1; j++) diff[j] = samples[j+1] - samples[j];
        for (int j = 0; j < D-1; j++) feat[64 + j] = diff[j];
        // second diff
        float diff2[D-2];
        for (int j = 0; j < D-2; j++) diff2[j] = diff[j+1] - diff[j];
        for (int j = 0; j < D-2; j++) feat[127 + j] = diff2[j];

        // mean, std
        float sum = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < D; j++) { sum += samples[j]; sum2 += samples[j] * samples[j]; }
        float mean_s = sum / D;
        float std_s = sqrtf(sum2 / D - mean_s * mean_s);
        feat[189] = mean_s;
        feat[190] = std_s;

        // autocorr lag 1,2,3
        float energy = sum2 + 1e-8f;
        for (int lag = 1; lag <= 3; lag++) {
            float ac = 0.0f;
            for (int j = 0; j < D - lag; j++) ac += samples[j] * samples[j + lag];
            feat[190 + lag] = ac / energy;
        }

        // zero-crossing count of diff
        int zc = 0;
        for (int j = 0; j < D - 2; j++) if (diff[j] * diff[j+1] < 0.0f) zc++;
        feat[194] = (float)zc;

        // max abs diff, max abs diff2
        float max_ad = 0.0f, max_ad2 = 0.0f;
        for (int j = 0; j < D-1; j++) { float a = fabsf(diff[j]); if (a > max_ad) max_ad = a; }
        for (int j = 0; j < D-2; j++) { float a = fabsf(diff2[j]); if (a > max_ad2) max_ad2 = a; }
        feat[195] = max_ad;
        feat[196] = max_ad2;

        // energy diff, energy diff2
        float ed = 0.0f, ed2 = 0.0f;
        for (int j = 0; j < D-1; j++) ed += diff[j] * diff[j];
        for (int j = 0; j < D-2; j++) ed2 += diff2[j] * diff2[j];
        feat[197] = ed;
        feat[198] = ed2;

        // normalize and linear score
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < F; j++) {
            float nf = (feat[j] - mean[j]) / std[j];
            for (int c = 0; c < C; c++) scores[c] += nf * W[(long)j * C + c];
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```