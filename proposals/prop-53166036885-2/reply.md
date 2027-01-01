```hypothesis
Family: label-sinfeat (sinusoid anomaly features + small MLP). The 64-byte windows are quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. Handcrafted features (mean, std, differences, autocorrelations, level-shift, peak count) capture these distortions in 20 dense dimensions, then a 16-unit ReLU MLP models non-linear interactions. This reduces input dimensionality from 64×256 one-hot to 20 features, cutting inference cost while preserving signal structure. If features miss subtle frequency-change signatures, dev accuracy will not exceed label-linear (~0.97).
```
```python
"""label-sinfeat: 20 handcrafted features + 16-unit ReLU MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53494E46  # "SINF"
NFEAT = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: (64,) uint8 -> float32
    x = x.astype(np.float32)
    n = len(x)
    # basic stats
    mean = x.mean()
    std = x.std() + 1e-6
    f = [mean, std, x.min(), x.max()]
    # first differences
    d1 = x[1:] - x[:-1]
    f += [d1.mean(), d1.std() + 1e-6, np.abs(d1).max()]
    # second differences
    d2 = d1[1:] - d1[:-1]
    f += [d2.mean(), d2.std() + 1e-6, np.abs(d2).max()]
    # autocorrelations lag 1..4
    xc = x - mean
    denom = np.dot(xc, xc) + 1e-6
    for lag in (1, 2, 3, 4):
        f.append(np.dot(xc[:-lag], xc[lag:]) / denom)
    # zero-crossing rate of d1
    zc = ((d1[:-1] * d1[1:]) < 0).sum()
    f.append(zc / (len(d1) - 1))
    # mean absolute differences
    f += [np.abs(d1).mean(), np.abs(d2).mean()]
    # level shift: second half mean - first half mean
    f.append(x[32:].mean() - x[:32].mean())
    # max absolute deviation from mean
    f.append(np.abs(xc).max())
    # peak count (local maxima)
    peaks = ((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])).sum()
    f.append(float(peaks))
    return np.array(f, dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # compute features
    X = np.stack([compute_features(X_bytes[i]) for i in range(n)])  # (n, 20)
    # standardize features
    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0) + 1e-6
    X = (X - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # init MLP
    W1 = (rng.uniform(-1, 1, (NFEAT, H)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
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
            xb, yb = X[idx], y[idx]
            # forward
            h = np.maximum(xb @ W1 + b1, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yb)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[h == 0] = 0
            grad_W1 = xb.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", MAGIC, d, NFEAT, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-sinfeat infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one byte class (0/1). */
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
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = xf[i] - mean; var += d * d; }
    float std = sqrtf(var / 64.0f) + 1e-6f;
    float minv = xf[0], maxv = xf[0];
    for (int i = 1; i < 64; i++) { if (xf[i] < minv) minv = xf[i]; if (xf[i] > maxv) maxv = xf[i]; }
    feat[0] = mean; feat[1] = std; feat[2] = minv; feat[3] = maxv;

    float d1[63];
    for (int i = 0; i < 63; i++) d1[i] = xf[i+1] - xf[i];
    float mean_d1 = 0.0f, std_d1 = 0.0f, max_abs_d1 = 0.0f;
    for (int i = 0; i < 63; i++) { mean_d1 += d1[i]; float ad = fabsf(d1[i]); if (ad > max_abs_d1) max_abs_d1 = ad; }
    mean_d1 /= 63.0f;
    for (int i = 0; i < 63; i++) { float d = d1[i] - mean_d1; std_d1 += d * d; }
    std_d1 = sqrtf(std_d1 / 63.0f) + 1e-6f;
    feat[4] = mean_d1; feat[5] = std_d1; feat[6] = max_abs_d1;

    float d2[62];
    for (int i = 0; i < 62; i++) d2[i] = d1[i+1] - d1[i];
    float mean_d2 = 0.0f, std_d2 = 0.0f, max_abs_d2 = 0.0f;
    for (int i = 0; i < 62; i++) { mean_d2 += d2[i]; float ad = fabsf(d2[i]); if (ad > max_abs_d2) max_abs_d2 = ad; }
    mean_d2 /= 62.0f;
    for (int i = 0; i < 62; i++) { float d = d2[i] - mean_d2; std_d2 += d * d; }
    std_d2 = sqrtf(std_d2 / 62.0f) + 1e-6f;
    feat[7] = mean_d2; feat[8] = std_d2; feat[9] = max_abs_d2;

    // autocorrelations
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = xf[i] - mean;
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) denom += xc[i] * xc[i];
    denom += 1e-6f;
    for (int lag = 1; lag <= 4; lag++) {
        float num = 0.0f;
        for (int i = 0; i < 64 - lag; i++) num += xc[i] * xc[i + lag];
        feat[10 + lag - 1] = num / denom;
    }

    // zero-crossing rate of d1
    int zc = 0;
    for (int i = 0; i < 62; i++) if (d1[i] * d1[i+1] < 0.0f) zc++;
    feat[14] = (float)zc / 62.0f;

    // mean absolute differences
    float mad1 = 0.0f, mad2 = 0.0f;
    for (int i = 0; i < 63; i++) mad1 += fabsf(d1[i]);
    for (int i = 0; i < 62; i++) mad2 += fabsf(d2[i]);
    feat[15] = mad1 / 63.0f;
    feat[16] = mad2 / 62.0f;

    // level shift
    float mean_first = 0.0f, mean_second = 0.0f;
    for (int i = 0; i < 32; i++) mean_first += xf[i];
    for (int i = 32; i < 64; i++) mean_second += xf[i];
    feat[17] = mean_second / 32.0f - mean_first / 32.0f;

    // max absolute deviation from mean
    float max_dev = 0.0f;
    for (int i = 0; i < 64; i++) { float ad = fabsf(xc[i]); if (ad > max_dev) max_dev = ad; }
    feat[18] = max_dev;

    // peak count
    int peaks = 0;
    for (int i = 1; i < 63; i++) if (xf[i] > xf[i-1] && xf[i] > xf[i+1]) peaks++;
    feat[19] = (float)peaks;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x53494E46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], nfeat = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || nfeat != 20 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + (size_t)nfeat * 2 + (size_t)nfeat * H + H + (size_t)H * C + C;
    if (nw != 20 + (long)expected * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *feat_mean = (float *)(hd + 5);
    float *feat_std  = feat_mean + nfeat;
    float *W1 = feat_std + nfeat;
    float *b1 = W1 + (size_t)nfeat * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20], hidden[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(xi, feat);
        // standardize
        for (int j = 0; j < nfeat; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        // hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < nfeat; j++) sum += feat[j] * W1[(size_t)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```