```hypothesis
Family: label-featmlp (feature-based MLP for time-series anomalies). Computes 16 hand-crafted features (mean, std, differences, autocorrelations, zero-crossings, energy) from each 64-sample window, standardizes them, and feeds a small ReLU MLP (16→32→2). Captures temporal structure (spikes, shifts, frequency changes) that per-byte linear models miss. If dev accuracy does not exceed label-linear by ≥1%, the features are insufficient or the MLP overfits.
```
```python
import json, math, struct, sys

import numpy as np

F = 16
H = 32
C = 2
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def compute_features(x):  # x: (64,) uint8
    x = x.astype(np.float32)
    n = len(x)
    mean = x.mean()
    std = x.std() + 1e-8
    minv = x.min()
    maxv = x.max()
    diff1 = x[1:] - x[:-1]
    mean_abs_diff1 = np.abs(diff1).mean()
    std_diff1 = diff1.std()
    max_diff1 = diff1.max()
    diff2 = x[2:] - 2 * x[1:-1] + x[:-2]
    mean_diff2 = diff2.mean()
    std_diff2 = diff2.std()
    max_abs_diff2 = np.abs(diff2).max()
    x_demean = x - mean
    var = np.dot(x_demean, x_demean)
    acf = []
    for lag in (1, 2, 4, 8):
        if lag < n:
            corr = np.dot(x_demean[:-lag], x_demean[lag:]) / var
        else:
            corr = 0.0
        acf.append(corr)
    zc = np.sum((x_demean[:-1] * x_demean[1:]) < 0) / (n - 1)
    energy = np.mean(x * x)
    feats = np.array([mean, std, minv, maxv, mean_abs_diff1, std_diff1, max_diff1,
                      mean_diff2, std_diff2, max_abs_diff2,
                      acf[0], acf[1], acf[2], acf[3], zc, energy], dtype=np.float32)
    return feats


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    n = len(train_in)
    assert n == len(train_key)
    X = np.zeros((n, F), dtype=np.float32)
    for i, rec in enumerate(train_in):
        assert len(rec) == 64
        X[i] = compute_features(np.frombuffer(rec, dtype=np.uint8))
    y = np.array([r[0] for r in train_key], dtype=np.int64)

    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    X = (X - mean) / std

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X[idx], y[idx]
            a1 = x @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            g_h = g @ W2.T
            g_h[a1 <= 0] = 0
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            grad_W1 = x.T @ g_h + L2 * W1
            grad_b1 = g_h.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x46454154  # "FEAT"
    out = struct.pack("<4i", magic, F, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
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

static void compute_features(const unsigned char *x, float *feats) {
    float sum = 0.0f, sum2 = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float variance = sum2 / 64.0f - mean * mean;
    if (variance < 0) variance = 0;
    float std = sqrtf(variance) + 1e-8f;

    float mean_abs_diff1 = 0.0f, sum_diff1 = 0.0f, sum_diff1_sq = 0.0f, max_diff1 = -1e9f;
    for (int i = 1; i < 64; i++) {
        float d = (float)x[i] - (float)x[i-1];
        mean_abs_diff1 += fabsf(d);
        sum_diff1 += d;
        sum_diff1_sq += d * d;
        if (d > max_diff1) max_diff1 = d;
    }
    mean_abs_diff1 /= 63.0f;
    float mean_diff1 = sum_diff1 / 63.0f;
    float std_diff1 = sqrtf(fmaxf(0.0f, sum_diff1_sq / 63.0f - mean_diff1 * mean_diff1));

    float mean_diff2 = 0.0f, sum_diff2 = 0.0f, sum_diff2_sq = 0.0f, max_abs_diff2 = 0.0f;
    for (int i = 2; i < 64; i++) {
        float d = (float)x[i] - 2.0f * (float)x[i-1] + (float)x[i-2];
        sum_diff2 += d;
        sum_diff2_sq += d * d;
        float ad = fabsf(d);
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
    }
    mean_diff2 = sum_diff2 / 62.0f;
    float std_diff2 = sqrtf(fmaxf(0.0f, sum_diff2_sq / 62.0f - mean_diff2 * mean_diff2));

    float x_demean[64];
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        x_demean[i] = (float)x[i] - mean;
        var += x_demean[i] * x_demean[i];
    }
    float acf[4] = {0};
    int lags[4] = {1, 2, 4, 8};
    for (int li = 0; li < 4; li++) {
        int lag = lags[li];
        if (lag < 64) {
            float corr = 0.0f;
            for (int i = 0; i < 64 - lag; i++) corr += x_demean[i] * x_demean[i + lag];
            acf[li] = corr / var;
        }
    }

    float zc = 0.0f;
    for (int i = 0; i < 63; i++) {
        if (x_demean[i] * x_demean[i+1] < 0) zc += 1.0f;
    }
    zc /= 63.0f;

    float energy = sum2 / 64.0f;

    feats[0] = mean;
    feats[1] = std;
    feats[2] = minv;
    feats[3] = maxv;
    feats[4] = mean_abs_diff1;
    feats[5] = std_diff1;
    feats[6] = max_diff1;
    feats[7] = mean_diff2;
    feats[8] = std_diff2;
    feats[9] = max_abs_diff2;
    feats[10] = acf[0];
    feats[11] = acf[1];
    feats[12] = acf[2];
    feats[13] = acf[3];
    feats[14] = zc;
    feats[15] = energy;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 16 || C != 2 || H != 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = 2L * F + (long)F * H + H + (long)H * C + C;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + F;
    const float *W1 = std + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feats = malloc(sizeof(float) * F);
    float *h = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats);
        for (int j = 0; j < F; j++) {
            feats[j] = (feats[j] - mean[j]) / std[j];
        }
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int j = 0; j < F; j++) sum += feats[j] * W1[(long)j * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```