```hypothesis
Family: label-temporal (linear model on handcrafted temporal features).
Why: Anomalies are temporal patterns (spikes, level shifts, frequency changes) invisible to per-byte independent features. Ten cheap time-domain statistics (moments, differences, zero-crossings, autocorrelations) capture these; a linear model on them should beat label-linear at similar CPU cost.
Failure: Dev accuracy does not exceed label-linear by >1% or inference cost >2x label-linear.
```

```python
"""label-temporal: linear model on 10 handcrafted temporal features for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1)"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 10
MAGIC = 0x414E4F4D  # "ANOM"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 10) float32 features."""
    n = X_bytes.shape[0]
    feat = np.zeros((n, N_FEAT), dtype=np.float32)
    # Dequantize: (byte/255)*8 - 4  -> original range ~[-4,4]
    x = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0
    for i in range(n):
        xi = x[i]
        mean = xi.mean()
        std = xi.std()
        if std == 0:
            std = 1.0
        centered = xi - mean
        diff1 = xi[1:] - xi[:-1]
        diff2 = xi[2:] - 2 * xi[1:-1] + xi[:-2]
        feat[i, 0] = mean
        feat[i, 1] = std
        feat[i, 2] = np.abs(diff1).max()
        feat[i, 3] = np.abs(diff1).mean()
        feat[i, 4] = np.abs(diff2).max() if len(diff2) else 0.0
        feat[i, 5] = np.abs(diff2).mean() if len(diff2) else 0.0
        signs = np.sign(centered)
        zc = np.sum(signs[1:] != signs[:-1])
        feat[i, 6] = zc / 63.0
        denom = np.sum(centered * centered) + 1e-8
        feat[i, 7] = np.sum(centered[:-1] * centered[1:]) / denom
        feat[i, 8] = np.sum(centered[:-2] * centered[2:]) / denom if len(centered) > 2 else 0.0
        feat[i, 9] = np.mean((centered / std) ** 3)
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    feat = compute_features(X_bytes)
    # Normalize features on training set
    f_mean = feat.mean(axis=0)
    f_std = feat.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = ((feat - f_mean) / f_std).astype(np.float32)

    n, k = Z.shape
    assert k == N_FEAT
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, n_feat, f_mean[10], f_std[10], W[10][2], b[2] all float32 little-endian
    out = struct.pack("<2i", MAGIC, N_FEAT)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-temporal inference: ./infer weights.bin in.rec N
 * Computes 10 temporal features per 64-byte window, normalizes, linear classification. */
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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = (int)hd[1];
    if (n_feat != 10) { fprintf(stderr, "unexpected n_feat %d\n", n_feat); return 3; }
    const float *f_mean = (const float *)(hd + 2);
    const float *f_std = f_mean + n_feat;
    const float *W = f_std + n_feat;
    const float *b = W + n_feat * 2;
    long expected = 8 + (long)n_feat * 4 * sizeof(float) + (long)n_feat * 2 * sizeof(float) + 2 * sizeof(float);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize and compute features in one pass
        float sum = 0.0f, sum2 = 0.0f;
        float xvals[64];
        for (int j = 0; j < 64; j++) {
            float v = xi[j] * (8.0f / 255.0f) - 4.0f;
            xvals[j] = v;
            sum += v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float c = xvals[j] - mean;
            sum2 += c * c;
        }
        float std = sqrtf(sum2 / 64.0f);
        if (std == 0.0f) std = 1.0f;

        float max_abs_diff1 = 0.0f, sum_abs_diff1 = 0.0f;
        float max_abs_diff2 = 0.0f, sum_abs_diff2 = 0.0f;
        int zero_cross = 0;
        float ac1_num = 0.0f, ac2_num = 0.0f;
        float denom = sum2 + 1e-8f;
        float skew_sum = 0.0f;

        for (int j = 0; j < 63; j++) {
            float d1 = xvals[j+1] - xvals[j];
            float ad1 = fabsf(d1);
            if (ad1 > max_abs_diff1) max_abs_diff1 = ad1;
            sum_abs_diff1 += ad1;
            if (j < 62) {
                float d2 = xvals[j+2] - 2.0f * xvals[j+1] + xvals[j];
                float ad2 = fabsf(d2);
                if (ad2 > max_abs_diff2) max_abs_diff2 = ad2;
                sum_abs_diff2 += ad2;
            }
            // zero crossing on centered
            float c1 = xvals[j] - mean;
            float c2 = xvals[j+1] - mean;
            if ((c1 > 0 && c2 < 0) || (c1 < 0 && c2 > 0)) zero_cross++;
            ac1_num += c1 * c2;
            if (j < 62) {
                float c3 = xvals[j+2] - mean;
                ac2_num += c1 * c3;
            }
            skew_sum += (c1 / std) * (c1 / std) * (c1 / std);
        }
        // last centered for skew
        float cl = xvals[63] - mean;
        skew_sum += (cl / std) * (cl / std) * (cl / std);

        feat[0] = mean;
        feat[1] = std;
        feat[2] = max_abs_diff1;
        feat[3] = sum_abs_diff1 / 63.0f;
        feat[4] = max_abs_diff2;
        feat[5] = sum_abs_diff2 / 62.0f;
        feat[6] = zero_cross / 63.0f;
        feat[7] = ac1_num / denom;
        feat[8] = ac2_num / denom;
        feat[9] = skew_sum / 64.0f;

        // Normalize
        for (int f = 0; f < 10; f++) feat[f] = (feat[f] - f_mean[f]) / f_std[f];

        // Linear scores
        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < 10; f++) {
            scores[0] += feat[f] * W[f * 2 + 0];
            scores[1] += feat[f] * W[f * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```