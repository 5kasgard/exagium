```hypothesis
We propose a new family "label-feat-linear": a logistic regression on 8 handcrafted features (mean, variance, min, max, max absolute difference, mean absolute difference, zero‑crossing rate, sum of squared differences) extracted from the 64‑byte window. These features are designed to capture the injected anomalies (spike, level shift, frequency change) while reducing dimensionality from 64 to 8, yielding lower inference cost. If dev accuracy does not exceed label‑linear, the feature set is insufficient for this anomaly type.
```

```python
"""label-feat-linear: logistic regression on 8 handcrafted features from 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: int32 magic 0x414E4F4D, F, C, reserved; float32 feature_mean[F], feature_std[F], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # "ANOM"
F = 8  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8 -> (n, 8) float32
    Xf = X.astype(np.float32)
    n = Xf.shape[0]
    feats = np.zeros((n, F), dtype=np.float32)
    feats[:, 0] = Xf.mean(axis=1)                     # mean
    feats[:, 1] = Xf.var(axis=1)                      # variance
    feats[:, 2] = Xf.max(axis=1)                      # max
    feats[:, 3] = Xf.min(axis=1)                      # min
    diff = np.abs(Xf[:, 1:] - Xf[:, :-1])             # absolute differences (63)
    feats[:, 4] = diff.max(axis=1)                    # max abs diff
    feats[:, 5] = diff.mean(axis=1)                   # mean abs diff
    centered = Xf - feats[:, 0:1]
    zero_cross = ((centered[:, :-1] * centered[:, 1:]) < 0).sum(axis=1)
    feats[:, 6] = zero_cross / 63.0                   # zero-crossing rate
    feats[:, 7] = (diff ** 2).sum(axis=1)             # sum of squared differences
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Compute features on all training data
    feats = compute_features(X_bytes)
    n = feats.shape[0]

    # Normalize features using training statistics
    feat_mean = feats.mean(axis=0).astype(np.float32)
    feat_std = feats.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    feats_norm = (feats - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # Initialize weights: W (F, C), b (C)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = feats_norm[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            logits = z @ W + b
            g = sg(logits)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)

            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights file
    header = struct.pack("<4i", MAGIC, F, C, 0)
    out = bytearray()
    out += header
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class index). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 8 || C != 2) { fprintf(stderr, "bad F/C\n"); return 3; }
    long expected = 16L + 4L * (2L * F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Compute features from 64 bytes
        float sum = 0.0f, sum_sq = 0.0f;
        float max_val = -1e9f, min_val = 1e9f;
        float max_abs_diff = 0.0f, sum_abs_diff = 0.0f, sum_sq_diff = 0.0f;
        float prev = xi[0];
        sum += prev; sum_sq += prev * prev;
        if (prev > max_val) max_val = prev;
        if (prev < min_val) min_val = prev;

        for (int j = 1; j < 64; j++) {
            float cur = xi[j];
            sum += cur; sum_sq += cur * cur;
            if (cur > max_val) max_val = cur;
            if (cur < min_val) min_val = cur;
            float diff = cur - prev;
            float abs_diff = fabsf(diff);
            if (abs_diff > max_abs_diff) max_abs_diff = abs_diff;
            sum_abs_diff += abs_diff;
            sum_sq_diff += diff * diff;
            prev = cur;
        }

        float mean = sum / 64.0f;
        float variance = sum_sq / 64.0f - mean * mean;

        // zero-crossing rate
        float centered0 = xi[0] - mean;
        int zero_cross = 0;
        for (int j = 1; j < 64; j++) {
            float centered = xi[j] - mean;
            if (centered0 * centered < 0.0f) zero_cross++;
            centered0 = centered;
        }
        float zcr = zero_cross / 63.0f;

        // Assemble features
        float feats[8] = {mean, variance, max_val, min_val,
                          max_abs_diff, sum_abs_diff / 63.0f, zcr, sum_sq_diff};

        // Normalize
        for (int f = 0; f < F; f++) {
            feats[f] = (feats[f] - feat_mean[f]) / feat_std[f];
        }

        // Compute logits
        float logits[2] = {b[0], b[1]};
        for (int f = 0; f < F; f++) {
            float w0 = W[(long)f * C + 0];
            float w1 = W[(long)f * C + 1];
            logits[0] += feats[f] * w0;
            logits[1] += feats[f] * w1;
        }

        // Argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```