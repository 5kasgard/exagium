```hypothesis
Family: label-stat (statistical features + linear classifier). Anomalies (spikes, level shifts, frequency changes) alter global statistics (mean, variance, max diff, autocorrelation) more than individual bytes. A linear model on 11 handcrafted features should capture these changes with far fewer parameters and lower inference cost than per-byte linear. If dev accuracy does not beat label-linear, it suggests the anomalies are better detected by local byte patterns than by global statistics.
```
```python
"""label-stat: statistical features + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"
N_FEATURES = 11
N_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, N_FEATURES) float64"""
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float64)  # 0..255
    feats = np.zeros((n, N_FEATURES), dtype=np.float64)
    for i in range(n):
        x = X[i]
        # 1 mean, 2 std, 3 max, 4 min
        mu = x.mean()
        sd = x.std()
        feats[i, 0] = mu
        feats[i, 1] = sd
        feats[i, 2] = x.max()
        feats[i, 3] = x.min()
        # 5 max abs first diff
        diff1 = np.abs(np.diff(x))
        feats[i, 4] = diff1.max() if len(diff1) else 0.0
        # 6 max abs second diff
        if len(x) >= 3:
            diff2 = np.abs(x[2:] - 2*x[1:-1] + x[:-2])
            feats[i, 5] = diff2.max()
        else:
            feats[i, 5] = 0.0
        # 7 count high (>200), 8 count low (<55)
        feats[i, 6] = np.sum(x > 200)
        feats[i, 7] = np.sum(x < 55)
        # 9 autocorrelation lag 1
        if sd > 1e-8:
            xc = x - mu
            feats[i, 8] = np.sum(xc[1:] * xc[:-1]) / np.sum(xc * xc)
        else:
            feats[i, 8] = 0.0
        # 10 energy of first diff
        feats[i, 9] = np.sum(diff1 * diff1)
        # 11 energy of second diff
        if len(x) >= 3:
            d2 = x[2:] - 2*x[1:-1] + x[:-2]
            feats[i, 10] = np.sum(d2 * d2)
        else:
            feats[i, 10] = 0.0
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == N_CLASSES

    # Extract features
    Z = extract_features(X_bytes)  # (n, N_FEATURES)
    n, k = Z.shape
    assert k == N_FEATURES

    # Standardize features on training set
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    # Initialize linear weights
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx].astype(np.float32), y[idx]
            # Softmax gradient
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

    # Write weights.bin
    # header: magic, n_features, n_classes
    # then float32 mu[k], sd[k], W[k*C], b[C]
    out = struct.pack("<3i", MAGIC, N_FEATURES, N_CLASSES)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-stat infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x53544154) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_features = hd[1], n_classes = hd[2];
    if (n_features != 11 || n_classes != 2) { fprintf(stderr, "unexpected model dims\n"); return 3; }
    long expected = 12L + 4L * n_features * 2 + 4L * n_features * n_classes + 4L * n_classes;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + n_features;
    const float *W = sd + n_features;
    const float *b = W + (long)n_features * n_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[11], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Compute features from 64 bytes (xi)
        double sum = 0.0, sum2 = 0.0;
        double maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            double v = xi[j];
            sum += v;
            sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        double mean = sum / 64.0;
        double variance = sum2 / 64.0 - mean * mean;
        double std = variance > 0 ? sqrt(variance) : 0.0;

        double max_diff1 = 0.0, max_diff2 = 0.0;
        double energy_diff1 = 0.0, energy_diff2 = 0.0;
        int count_high = 0, count_low = 0;
        double autocorr_num = 0.0, autocorr_den = 0.0;

        for (int j = 0; j < 64; j++) {
            double v = xi[j];
            if (v > 200) count_high++;
            if (v < 55) count_low++;
            if (j > 0) {
                double d1 = v - xi[j-1];
                double ad1 = d1 >= 0 ? d1 : -d1;
                if (ad1 > max_diff1) max_diff1 = ad1;
                energy_diff1 += d1 * d1;
            }
            if (j > 1) {
                double d2 = v - 2*xi[j-1] + xi[j-2];
                double ad2 = d2 >= 0 ? d2 : -d2;
                if (ad2 > max_diff2) max_diff2 = ad2;
                energy_diff2 += d2 * d2;
            }
            if (j > 0) {
                autocorr_num += (v - mean) * (xi[j-1] - mean);
            }
            autocorr_den += (v - mean) * (v - mean);
        }
        double autocorr = (autocorr_den > 1e-8) ? autocorr_num / autocorr_den : 0.0;

        // Fill feature array
        feat[0] = (float)mean;
        feat[1] = (float)std;
        feat[2] = (float)maxv;
        feat[3] = (float)minv;
        feat[4] = (float)max_diff1;
        feat[5] = (float)max_diff2;
        feat[6] = (float)count_high;
        feat[7] = (float)count_low;
        feat[8] = (float)autocorr;
        feat[9] = (float)energy_diff1;
        feat[10] = (float)energy_diff2;

        // Standardize
        for (int f = 0; f < 11; f++) {
            feat[f] = (feat[f] - mu[f]) / sd[f];
        }

        // Linear scores
        score[0] = b[0];
        score[1] = b[1];
        for (int f = 0; f < 11; f++) {
            score[0] += feat[f] * W[f * 2 + 0];
            score[1] += feat[f] * W[f * 2 + 1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```