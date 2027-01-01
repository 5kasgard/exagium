```hypothesis
The anomaly windows contain injected spikes, level shifts, or frequency changes in a sinusoidal signal. These anomalies manifest strongly in temporal derivatives (differences) and basic statistics. A linear classifier on a small set of handcrafted temporal features (mean, std, min, max, and max of 1st/2nd/3rd differences) will capture these anomalies more effectively than a linear model on raw bytes, while adding negligible compute cost (only 8 features per 64-byte window). If this family does not beat label-linear on dev accuracy, it would indicate that the raw byte representation already contains sufficient linear separability or that the chosen features are insufficient.
```

```python
"""label-temporal-linear: linear model on handcrafted temporal features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x54454D50, d=8, H=0, C=2; float32 feature_means[8], feature_stds[8], W[8*2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D50  # 'TEMP'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feats = np.zeros((n, 8), dtype=np.float32)
    x = X.astype(np.float32)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # 2: max abs first diff
    d1 = np.abs(np.diff(x, axis=1))
    feats[:, 2] = d1.max(axis=1)
    # 3: max abs second diff
    d2 = np.abs(x[:, 2:] - 2*x[:, 1:-1] + x[:, :-2])
    feats[:, 3] = d2.max(axis=1)
    # 4: max abs third diff
    d3 = np.abs(x[:, 3:] - 3*x[:, 2:-1] + 3*x[:, 1:-2] - x[:, :-3])
    feats[:, 4] = d3.max(axis=1)
    # 5: min
    feats[:, 5] = x.min(axis=1)
    # 6: max
    feats[:, 6] = x.max(axis=1)
    # 7: mean abs first diff
    feats[:, 7] = d1.mean(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Compute features
    Z = compute_features(X_bytes)

    # Normalize features
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std

    rng = np.random.default_rng(SEED)
    k = Z.shape[1]
    W = np.zeros((k, C), np.float32)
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
            # softmax gradient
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

    # Write weights
    out = struct.pack("<4i", MAGIC, k, 0, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-temporal-linear inference: ./infer weights.bin in.rec N
 * Computes 8 temporal features per 64-byte window, normalizes, applies linear classifier. */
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

static void compute_features(const unsigned char *x, float *feat) {
    // x: 64 bytes
    float sum = 0.0f, sum_sq = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum_sq += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    feat[0] = mean;
    feat[1] = sqrtf(sum_sq / 64.0f - mean * mean); // std
    feat[5] = minv;
    feat[6] = maxv;

    float max_d1 = 0.0f, sum_d1 = 0.0f;
    float max_d2 = 0.0f, max_d3 = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = fabsf((float)x[i] - (float)x[i-1]);
        if (d > max_d1) max_d1 = d;
        sum_d1 += d;
    }
    feat[2] = max_d1;
    feat[7] = sum_d1 / 63.0f;

    for (int i = 2; i < 64; i++) {
        float d = fabsf((float)x[i] - 2.0f*(float)x[i-1] + (float)x[i-2]);
        if (d > max_d2) max_d2 = d;
    }
    feat[3] = max_d2;

    for (int i = 3; i < 64; i++) {
        float d = fabsf((float)x[i] - 3.0f*(float)x[i-1] + 3.0f*(float)x[i-2] - (float)x[i-3]);
        if (d > max_d3) max_d3 = d;
    }
    feat[4] = max_d3;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 8 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (d + d + d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 4);
    const float *f_std = f_mean + d;
    const float *W = f_std + d;
    const float *b = W + d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], norm_feat[8], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < 8; j++) norm_feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        for (int c = 0; c < 2; c++) {
            float s = b[c];
            for (int j = 0; j < 8; j++) s += norm_feat[j] * W[j * 2 + c];
            scores[c] = s;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```