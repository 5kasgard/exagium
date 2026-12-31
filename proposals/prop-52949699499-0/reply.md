```hypothesis
Family: label-temporal-linear. It extracts 10 handcrafted temporal features (mean, std, max, min, max_abs_diff, zero_crossings, autocorr_lag1, autocorr_lag2, mean_abs_diff, energy) from the 64-sample window, standardizes them, and applies a linear classifier. This directly targets the three anomaly types (spike, level shift, frequency change) with far fewer parameters (10*2 weights) and lower inference cost than label-linear's 16384 weights. Failure to beat label-linear would indicate the per-byte linear model already captures these patterns or our features are insufficient.
```

```python
"""label-temporal-linear: temporal features + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D50  # "TEMP"
K = 10  # number of features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    # (x+4)/8*255 rounded and clipped -> x in [-4,4]
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    feats = np.zeros((n, K), dtype=np.float32)
    for i in range(n):
        x = dequantize(X_bytes[i])
        # 1 mean
        mean = x.mean()
        # 2 std
        std = x.std()
        # 3 max
        mx = x.max()
        # 4 min
        mn = x.min()
        # 5 max_abs_diff
        diff = np.abs(np.diff(x))
        max_abs_diff = diff.max() if diff.size else 0.0
        # 6 zero_crossings
        zero_cross = np.sum(x[:-1] * x[1:] < 0)
        # 7 autocorr_lag1
        if n > 1:
            ac1_num = np.sum(x[:-1] * x[1:])
            ac_den = np.sum(x * x)
            ac1 = ac1_num / ac_den if ac_den > 0 else 0.0
        else:
            ac1 = 0.0
        # 8 autocorr_lag2
        if n > 2:
            ac2_num = np.sum(x[:-2] * x[2:])
            ac2 = ac2_num / ac_den if ac_den > 0 else 0.0
        else:
            ac2 = 0.0
        # 9 mean_abs_diff
        mean_abs_diff = diff.mean() if diff.size else 0.0
        # 10 energy
        energy = np.mean(x * x)
        feats[i] = [mean, std, mx, mn, max_abs_diff, zero_cross, ac1, ac2, mean_abs_diff, energy]
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Extract features
    Z = extract_features(X_bytes)
    n, k = Z.shape
    assert k == K

    # Standardize features on training set
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # Linear model: W (K, C), b (C)
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, K, C, feat_mean[K], feat_std[K], W[K][C], b[C]
    out = struct.pack("<3i", MAGIC, K, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-temporal-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1). */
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
    int K = hd[1], C = hd[2];
    if (C != 2 || K != 10) { fprintf(stderr, "bad K or C\n"); return 3; }
    long expected = 12 + 4L * (2 * K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std  = feat_mean + K;
    const float *W = feat_std + K;
    const float *b = W + K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], z[10], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize to float[64]
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // 1 mean
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;

        // 2 std
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        float std = sqrtf(var / 64.0f);

        // 3 max, 4 min
        float mx = xf[0], mn = xf[0];
        for (int j = 1; j < 64; j++) {
            if (xf[j] > mx) mx = xf[j];
            if (xf[j] < mn) mn = xf[j];
        }

        // 5 max_abs_diff, 6 zero_crossings, 7 autocorr_lag1, 8 autocorr_lag2, 9 mean_abs_diff, 10 energy
        float max_abs_diff = 0.0f;
        int zero_cross = 0;
        float ac1_num = 0.0f, ac2_num = 0.0f, ac_den = 0.0f;
        float sum_abs_diff = 0.0f;
        float energy = 0.0f;
        for (int j = 0; j < 64; j++) {
            energy += xf[j] * xf[j];
            ac_den += xf[j] * xf[j];
        }
        for (int j = 0; j < 63; j++) {
            float diff = xf[j+1] - xf[j];
            float abs_diff = diff >= 0 ? diff : -diff;
            if (abs_diff > max_abs_diff) max_abs_diff = abs_diff;
            sum_abs_diff += abs_diff;
            if (xf[j] * xf[j+1] < 0.0f) zero_cross++;
            ac1_num += xf[j] * xf[j+1];
        }
        for (int j = 0; j < 62; j++) ac2_num += xf[j] * xf[j+2];

        float mean_abs_diff = sum_abs_diff / 63.0f;
        float ac1 = (ac_den > 0) ? ac1_num / ac_den : 0.0f;
        float ac2 = (ac_den > 0) ? ac2_num / ac_den : 0.0f;
        energy /= 64.0f;

        feat[0] = mean;
        feat[1] = std;
        feat[2] = mx;
        feat[3] = mn;
        feat[4] = max_abs_diff;
        feat[5] = (float)zero_cross;
        feat[6] = ac1;
        feat[7] = ac2;
        feat[8] = mean_abs_diff;
        feat[9] = energy;

        // Standardize
        for (int f = 0; f < K; f++) {
            z[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // Linear logits
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < K; f++) sum += z[f] * W[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```