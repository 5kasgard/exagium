```hypothesis
Family: label-tsfeat (time-series features + linear). Compute 8 robust statistics (mean, std, min, max, mean/max abs 1st diff, mean/max abs 2nd diff) from the 64-byte window, z-score them using training moments, then apply a 2-class linear layer. Anomalies (spike, level shift, freq change) strongly affect these moments, so a linear separator on them should outperform per-byte linear (label-linear) with far fewer parameters (8 vs 64*256). If dev accuracy does not beat label-linear, the per-byte model already captures the anomalies via its massive lookup tables.
```

```python
"""label-tsfeat: time-series features + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 8  # number of features
C = 2  # classes (fixed by task)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    x = X.astype(np.float64)          # 0..255
    n = x.shape[0]
    feats = np.zeros((n, F), dtype=np.float64)
    # 0: mean, 1: std, 2: max, 3: min
    feats[:,0] = x.mean(axis=1)
    feats[:,1] = x.std(axis=1)
    feats[:,2] = x.max(axis=1)
    feats[:,3] = x.min(axis=1)
    # first differences
    d1 = np.diff(x, axis=1)           # (n, 63)
    ad1 = np.abs(d1)
    feats[:,4] = ad1.mean(axis=1)     # mean abs 1st diff
    feats[:,5] = ad1.max(axis=1)      # max abs 1st diff
    # second differences
    d2 = np.diff(d1, axis=1)          # (n, 62)
    ad2 = np.abs(d2)
    feats[:,6] = ad2.mean(axis=1)     # mean abs 2nd diff
    feats[:,7] = ad2.max(axis=1)      # max abs 2nd diff
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # feature extraction
    Z = extract_features(X)           # (n, F) float64
    # z-score using training moments
    f_mean = Z.mean(axis=0)
    f_std  = Z.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std
    Z = Z.astype(np.float32)

    # linear model: W[F, C], b[C]
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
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

    # pack weights: magic, F, C; float32 f_mean[F], f_std[F], W[F*C], b[C]
    magic = 0x54534654  # 'TSFT'
    out = struct.pack("<3i", magic, F, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tsfeat infer: ./infer weights.bin in.rec N
 * Computes 8 time-series features per 64-byte window, normalizes, linear classification. */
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
    if (hd[0] != 0x54534654) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 8 || C != 2) { fprintf(stderr, "unexpected F,C\n"); return 3; }
    long expected = 12 + 4L * (2*F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std  = f_mean + F;
    const float *W      = f_std + F;
    const float *b      = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features in one pass
        float sum = 0.0f, sum_sq = 0.0f;
        float min_v = 255.0f, max_v = 0.0f;
        float prev = xi[0];
        float sum_abs_d1 = 0.0f, max_abs_d1 = 0.0f;
        float prev_d1 = 0.0f;
        float sum_abs_d2 = 0.0f, max_abs_d2 = 0.0f;

        sum += prev;
        sum_sq += prev * prev;
        if (prev < min_v) min_v = prev;
        if (prev > max_v) max_v = prev;

        for (int j = 1; j < 64; j++) {
            float cur = xi[j];
            sum += cur;
            sum_sq += cur * cur;
            if (cur < min_v) min_v = cur;
            if (cur > max_v) max_v = cur;

            float d1 = cur - prev;
            float ad1 = fabsf(d1);
            sum_abs_d1 += ad1;
            if (ad1 > max_abs_d1) max_abs_d1 = ad1;

            if (j >= 2) {
                float d2 = d1 - prev_d1;
                float ad2 = fabsf(d2);
                sum_abs_d2 += ad2;
                if (ad2 > max_abs_d2) max_abs_d2 = ad2;
            }
            prev_d1 = d1;
            prev = cur;
        }

        float mean = sum / 64.0f;
        float variance = sum_sq / 64.0f - mean * mean;
        float std = variance > 0.0f ? sqrtf(variance) : 0.0f;
        float mean_abs_d1 = sum_abs_d1 / 63.0f;
        float mean_abs_d2 = sum_abs_d2 / 62.0f;

        feat[0] = mean;
        feat[1] = std;
        feat[2] = max_v;
        feat[3] = min_v;
        feat[4] = mean_abs_d1;
        feat[5] = max_abs_d1;
        feat[6] = mean_abs_d2;
        feat[7] = max_abs_d2;

        // normalize and compute scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < F; f++) {
            float nf = (feat[f] - f_mean[f]) / f_std[f];
            for (int c = 0; c < C; c++) scores[c] += nf * W[f * C + c];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```