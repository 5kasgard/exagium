```hypothesis
Family: label-stats-linear. Compute 11 handcrafted time-series statistics (mean, std, min, max, range, zero-crossings, autocorrelations at lags 1/2/4, max/mean absolute differences) from each 64-byte window, standardize with training statistics, then apply a linear classifier. This captures the sinusoidal structure and anomaly types (spike, level shift, frequency change) better than a bag-of-bytes linear model. If dev accuracy does not exceed label-linear by at least 0.5%, the features are insufficient.
```
```python
"""label-stats-linear: handcrafted statistics + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 11  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):  # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    feats = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        x = X_bytes[i].astype(np.float32)  # 0..255
        mean = x.mean()
        std = x.std()
        feats[i, 0] = mean
        feats[i, 1] = std
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        feats[i, 4] = feats[i, 3] - feats[i, 2]  # range
        # zero crossings
        zc = ((x[1:] - mean) * (x[:-1] - mean) < 0).sum()
        feats[i, 5] = zc
        # autocorrelations
        denom = ((x - mean) ** 2).sum()
        if denom > 0:
            for lag_idx, lag in enumerate([1, 2, 4]):
                num = ((x[:-lag] - mean) * (x[lag:] - mean)).sum()
                feats[i, 6 + lag_idx] = num / denom
        else:
            feats[i, 6:9] = 0.0
        # absolute differences
        diff = np.abs(x[1:] - x[:-1])
        feats[i, 9] = diff.max()
        feats[i, 10] = diff.mean()
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Feature extraction
    Z = extract_features(X_bytes)  # (n, F) float32
    # Standardize features using training set statistics
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # Linear model: W (F, C), b (C)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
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
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, F, C; then feat_mean[F], feat_std[F], W[F*C], b[C] (all float32 little-endian)
    magic = 0x53544C31  # 'STL1'
    out = struct.pack("<3i", magic, F, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-stats-linear inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0/1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x53544C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C != 2 || F != 11) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 12 + 4 * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std  = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[11], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float f[64];
        for (int j = 0; j < 64; j++) f[j] = (float)xi[j];

        // Compute features
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += f[j];
        mean /= 64.0f;

        float std = 0.0f, minv = f[0], maxv = f[0];
        for (int j = 0; j < 64; j++) {
            float d = f[j] - mean;
            std += d * d;
            if (f[j] < minv) minv = f[j];
            if (f[j] > maxv) maxv = f[j];
        }
        std = sqrtf(std / 64.0f);

        feat[0] = mean;
        feat[1] = std;
        feat[2] = minv;
        feat[3] = maxv;
        feat[4] = maxv - minv;

        // zero crossings
        int zc = 0;
        for (int j = 1; j < 64; j++) {
            float prod = (f[j] - mean) * (f[j-1] - mean);
            if (prod < 0.0f) zc++;
        }
        feat[5] = (float)zc;

        // autocorrelations
        float denom = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = f[j] - mean;
            denom += d * d;
        }
        if (denom > 0.0f) {
            for (int li = 0; li < 3; li++) {
                int lag = (li == 0) ? 1 : (li == 1 ? 2 : 4);
                float num = 0.0f;
                for (int j = 0; j < 64 - lag; j++) {
                    num += (f[j] - mean) * (f[j + lag] - mean);
                }
                feat[6 + li] = num / denom;
            }
        } else {
            feat[6] = feat[7] = feat[8] = 0.0f;
        }

        // absolute differences
        float max_abs_diff = 0.0f, sum_abs_diff = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d = fabsf(f[j] - f[j-1]);
            sum_abs_diff += d;
            if (d > max_abs_diff) max_abs_diff = d;
        }
        feat[9] = max_abs_diff;
        feat[10] = sum_abs_diff / 63.0f;

        // Standardize
        for (int j = 0; j < F; j++) {
            float s = feat_std[j];
            feat[j] = (feat[j] - feat_mean[j]) / (s > 0.0f ? s : 1.0f);
        }

        // Linear logits
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) sum += feat[j] * W[j * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```