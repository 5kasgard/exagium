```hypothesis
Family: statmlp (statistical features + tiny MLP). The 64-sample windows are quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. Hand-crafted time-domain statistics (moments, differences, autocorrelations) capture these distortions with few features. A 14→16→2 MLP adds non-linearity for separation. Beats label-linear (0.9695) by >1% accuracy at ~1/10th the inference cost (no per-byte tables). Failure: dev accuracy ≤0.9695 or feature computation mismatch between Python/C.
```
```python
import json, math, struct, sys
import numpy as np

# ──────────────────────────────────────────────────────────────
SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
D_FEAT, HIDDEN, CLASSES = 14, 16, 2
MAGIC = 0x414E4F4D  # 'ANOM'
# ──────────────────────────────────────────────────────────────

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):          # X: (n, 64) uint8 → (n, 14) float32
    n = X.shape[0]
    x = X.astype(np.float32)
    feats = np.empty((n, D_FEAT), np.float32)

    # 0 mean, 1 std
    mean = x.mean(axis=1)
    std = x.std(axis=1, ddof=0) + 1e-6
    feats[:,0] = mean
    feats[:,1] = std

    # centered
    xc = x - mean[:,None]

    # 2 skewness, 3 kurtosis (excess)
    m3 = (xc**3).mean(axis=1)
    m4 = (xc**4).mean(axis=1)
    feats[:,2] = m3 / (std**3)
    feats[:,3] = m4 / (std**4) - 3.0

    # 4 min, 5 max, 6 range
    feats[:,4] = x.min(axis=1)
    feats[:,5] = x.max(axis=1)
    feats[:,6] = feats[:,5] - feats[:,4]

    # 7 median absolute deviation
    med = np.median(x, axis=1)
    feats[:,7] = np.mean(np.abs(x - med[:,None]), axis=1)

    # 8 max |diff|, 9 mean |diff|
    diff = np.abs(x[:,1:] - x[:,:-1])
    feats[:,8] = diff.max(axis=1)
    feats[:,9] = diff.mean(axis=1)

    # 10 zero crossings of (x - mean)
    zc = ((xc[:,1:] * xc[:,:-1]) < 0).sum(axis=1)
    feats[:,10] = zc.astype(np.float32)

    # 11,12,13 autocorr lag 1,2,3
    var = (xc**2).sum(axis=1)
    for lag, col in [(1,11), (2,12), (3,13)]:
        num = (xc[:,lag:] * xc[:,:-lag]).sum(axis=1)
        feats[:,col] = num / (var + 1e-6)

    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # features
    F = compute_features(X)
    f_mean = F.mean(axis=0)
    f_std  = F.std(axis=0, ddof=0) + 1e-6
    Z = ((F - f_mean) / f_std).astype(np.float32)

    n, d = Z.shape
    assert d == D_FEAT

    rng = np.random.default_rng(SEED)
    # MLP: d → H → C
    W1 = (rng.uniform(-1, 1, (d, HIDDEN)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, CLASSES)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(CLASSES, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits -= logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            h = np.maximum(z @ W1 + b1, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = (g @ W2.T) * (h > 0)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, D_FEAT, HIDDEN, CLASSES)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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

/* compute 14 features from 64 uint8 samples */
static void compute_features(const unsigned char *x, float *feat,
                             const float *f_mean, const float *f_std) {
    float sum = 0, sum2 = 0, sum3 = 0, sum4 = 0;
    float minv = 255, maxv = 0;
    for (int i = 0; i < 64; i++) {
        float v = x[i];
        sum += v;
        minv = fminf(minv, v);
        maxv = fmaxf(maxv, v);
    }
    float mean = sum / 64.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        sum2 += d * d;
        sum3 += d * d * d;
        sum4 += d * d * d * d;
    }
    float var = sum2 / 64.0f;
    float std = sqrtf(var) + 1e-6f;

    feat[0] = (mean - f_mean[0]) / f_std[0];
    feat[1] = (std - f_mean[1]) / f_std[1];
    feat[2] = ((sum3 / 64.0f) / (std * std * std) - f_mean[2]) / f_std[2];
    feat[3] = (((sum4 / 64.0f) / (var * var)) - 3.0f - f_mean[3]) / f_std[3];
    feat[4] = (minv - f_mean[4]) / f_std[4];
    feat[5] = (maxv - f_mean[5]) / f_std[5];
    feat[6] = ((maxv - minv) - f_mean[6]) / f_std[6];

    /* median absolute deviation */
    float sorted[64];
    for (int i = 0; i < 64; i++) sorted[i] = x[i];
    for (int i = 0; i < 63; i++)
        for (int j = i + 1; j < 64; j++)
            if (sorted[j] < sorted[i]) { float t = sorted[i]; sorted[i] = sorted[j]; sorted[j] = t; }
    float med = (sorted[31] + sorted[32]) * 0.5f;
    float mad_sum = 0;
    for (int i = 0; i < 64; i++) mad_sum += fabsf(x[i] - med);
    feat[7] = ((mad_sum / 64.0f) - f_mean[7]) / f_std[7];

    /* diff stats */
    float max_diff = 0, mean_diff = 0;
    for (int i = 1; i < 64; i++) {
        float d = fabsf(x[i] - x[i-1]);
        max_diff = fmaxf(max_diff, d);
        mean_diff += d;
    }
    mean_diff /= 63.0f;
    feat[8] = (max_diff - f_mean[8]) / f_std[8];
    feat[9] = (mean_diff - f_mean[9]) / f_std[9];

    /* zero crossings */
    int zc = 0;
    for (int i = 1; i < 64; i++) {
        float d1 = x[i] - mean;
        float d0 = x[i-1] - mean;
        if (d1 * d0 < 0) zc++;
    }
    feat[10] = (zc - f_mean[10]) / f_std[10];

    /* autocorrelations */
    float var_sum = var * 64.0f;  // sum of (x-mean)^2
    for (int lag = 1, col = 11; lag <= 3; lag++, col++) {
        float num = 0;
        for (int i = lag; i < 64; i++)
            num += (x[i] - mean) * (x[i-lag] - mean);
        feat[col] = ((num / var_sum) - f_mean[col]) / f_std[col];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 14 || H != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 16
        + 2 * d * 4                          // f_mean, f_std
        + d * H * 4 + H * 4                  // W1, b1
        + H * C * 4 + C * 4;                 // W2, b2
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *f_mean = p; p += d;
    const float *f_std  = p; p += d;
    const float *W1 = p; p += d * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[14], hidden[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat, f_mean, f_std);

        /* hidden layer */
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < d; j++) sum += feat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        /* output layer */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```