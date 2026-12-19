```hypothesis
Family: label-temporal (feature-based logistic regression on temporal statistics).
Why: The anomalies (spikes, level shifts, frequency changes) are temporal patterns invisible to per-position linear models. A small set of robust features (mean, std, max diff, autocorrelations, zero-crossings) captures these with ~10 dimensions, yielding a tiny linear model that should exceed per-position linear accuracy at lower inference cost.
Failure: Dev accuracy does not exceed a well-tuned per-position baseline, or feature extraction cost makes inference slower than label-linear.
```

```python
"""label-temporal: logistic regression on hand-crafted temporal features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Features (10): mean, std, max, min, max_abs_diff, mean_abs_diff, acf1, acf2, acf3, zcr.
Exports: magic, n_feat, C, feat_mean[n], feat_std[n], W[n][C], b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 10
MAGIC = 0x54454D50  # 'TEMP'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float32)
    feats = np.zeros((n, N_FEAT), np.float32)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std (population)
    feats[:, 1] = x.std(axis=1, ddof=0)
    # 2: max
    feats[:, 2] = x.max(axis=1)
    # 3: min
    feats[:, 3] = x.min(axis=1)
    # differences
    diff = x[:, 1:] - x[:, :-1]  # (n, 63)
    abs_diff = np.abs(diff)
    # 4: max_abs_diff
    feats[:, 4] = abs_diff.max(axis=1)
    # 5: mean_abs_diff
    feats[:, 5] = abs_diff.mean(axis=1)
    # autocorrelations
    xc = x - feats[:, 0:1]
    var = (xc * xc).sum(axis=1)  # population variance * n
    for lag, col in [(1, 6), (2, 7), (3, 8)]:
        if lag < d:
            num = (xc[:, :-lag] * xc[:, lag:]).sum(axis=1)
            feats[:, col] = np.where(var > 0, num / var, 0.0)
        else:
            feats[:, col] = 0.0
    # 9: zero-crossing rate of centered signal
    signs = np.sign(xc)
    # treat 0 as positive for crossing count
    signs[signs == 0] = 1
    crossings = (signs[:, 1:] != signs[:, :-1]).sum(axis=1)
    feats[:, 9] = crossings / 63.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)

    Z = extract_features(X)  # (n, 10)
    # standardize on training set
    f_mean = Z.mean(axis=0).astype(np.float32)
    f_std = Z.std(axis=0, ddof=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std

    n, k = Z.shape
    # linear logits: W[k, C], b[C]
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, n_feat, C, _pad; f_mean[n], f_std[n], W[n][C], b[C]
    pad = np.array([0], dtype=np.int32)
    header = struct.pack("<4i", MAGIC, N_FEAT, C, 0)
    body = f_mean.astype("<f4").tobytes() + f_std.astype("<f4").tobytes()
    body += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-temporal infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights: magic 0x54454D50, n_feat, C, pad; float32 mean[n], std[n], W[n][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (C != 2 || n_feat != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (2L * n_feat + (long)n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *f_mean = (const float *)(hd + 4);
    const float *f_std = f_mean + n_feat;
    const float *W = f_std + n_feat;
    const float *b = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], z[10], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features on xi[64]
        float sum = 0.0f, sum2 = 0.0f;
        float maxv = -1e9f, minv = 1e9f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float d = (float)xi[j] - mean;
            sum2 += d * d;
        }
        float std = sqrtf(sum2 / 64.0f);

        float max_ad = 0.0f, mean_ad = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = fabsf((float)xi[j+1] - (float)xi[j]);
            if (d > max_ad) max_ad = d;
            mean_ad += d;
        }
        mean_ad /= 63.0f;

        // autocorrelations
        float acf1 = 0.0f, acf2 = 0.0f, acf3 = 0.0f;
        if (sum2 > 0.0f) {
            float num1 = 0.0f, num2 = 0.0f, num3 = 0.0f;
            for (int j = 0; j < 63; j++) num1 += ((float)xi[j] - mean) * ((float)xi[j+1] - mean);
            for (int j = 0; j < 62; j++) num2 += ((float)xi[j] - mean) * ((float)xi[j+2] - mean);
            for (int j = 0; j < 61; j++) num3 += ((float)xi[j] - mean) * ((float)xi[j+3] - mean);
            acf1 = num1 / sum2; acf2 = num2 / sum2; acf3 = num3 / sum2;
        }

        // zero-crossing rate
        int crossings = 0;
        float prev_sign = ((float)xi[0] - mean) >= 0 ? 1.0f : -1.0f;
        for (int j = 1; j < 64; j++) {
            float cur_sign = ((float)xi[j] - mean) >= 0 ? 1.0f : -1.0f;
            if (cur_sign != prev_sign) crossings++;
            prev_sign = cur_sign;
        }
        float zcr = crossings / 63.0f;

        feat[0] = mean; feat[1] = std; feat[2] = maxv; feat[3] = minv;
        feat[4] = max_ad; feat[5] = mean_ad;
        feat[6] = acf1; feat[7] = acf2; feat[8] = acf3; feat[9] = zcr;

        // standardize
        for (int f = 0; f < 10; f++) z[f] = (feat[f] - f_mean[f]) / f_std[f];

        // logits
        logits[0] = b[0]; logits[1] = b[1];
        for (int f = 0; f < 10; f++) {
            logits[0] += z[f] * W[f * 2 + 0];
            logits[1] += z[f] * W[f * 2 + 1];
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```