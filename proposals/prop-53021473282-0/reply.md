```hypothesis
The anomaly types (spike, level shift, frequency change) in noisy sinusoids create distinct temporal signatures: spikes increase kurtosis and max differences, level shifts create mean differences between halves, frequency changes alter zero-crossing rates and autocorrelation. A small MLP on 27 hand-crafted time-series features (moments, differences, zero-crossings, autocorrelations) captures these signatures more efficiently than per-byte lookup tables, targeting >0.98 accuracy at ~5000 instructions/item. Failure: dev accuracy ≤ 0.9695 (label-linear) or cost > 10k instructions.
```
```python
"""label-tsmlp: Time-series feature MLP for anomaly detection.
Features: 27 stats (moments, diffs, zero-crossings, autocorr, spike counts).
MLP: 27 -> 16 ReLU -> 2 softmax. Adam lr=3e-3, L2=1e-4, batch=64.
Weights: magic, d, H, C, feat_mean[d], feat_std[d], W1[d][H], b1[H], W2[H][C], b2[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 27), dtype=np.float32)
    Xf = X.astype(np.float32)
    for i in range(n):
        x = Xf[i]
        mean = x.mean()
        std = x.std() + 1e-8
        f[i, 0] = mean
        f[i, 1] = std
        f[i, 2] = x.min()
        f[i, 3] = x.max()
        f[i, 4] = f[i, 3] - f[i, 2]

        fd = x[1:] - x[:-1]  # 63
        f[i, 5] = fd.mean()
        f[i, 6] = fd.std()
        f[i, 7] = np.abs(fd).max()

        sd = fd[1:] - fd[:-1]  # 62
        f[i, 8] = sd.mean()
        f[i, 9] = sd.std()
        f[i, 10] = np.abs(sd).max()

        f[i, 11] = x[:32].mean()
        f[i, 12] = x[32:].mean()
        f[i, 13] = f[i, 12] - f[i, 11]

        xc = x - mean
        zc = ((xc[:-1] * xc[1:]) < 0).sum()
        zc1 = ((xc[:31] * xc[1:32]) < 0).sum()
        zc2 = ((xc[32:63] * xc[33:]) < 0).sum()
        f[i, 14] = zc
        f[i, 15] = zc1
        f[i, 16] = zc2
        f[i, 17] = (zc2 + 1.0) / (zc1 + 1.0)

        var = std * std
        for lag, idx in [(1, 18), (2, 19), (4, 20)]:
            if lag < 64:
                f[i, idx] = (xc[:-lag] * xc[lag:]).sum() / (var * (64 - lag))
            else:
                f[i, idx] = 0.0

        m3 = (xc ** 3).mean()
        m4 = (xc ** 4).mean()
        f[i, 21] = m3 / (var * std) if var > 0 else 0.0
        f[i, 22] = m4 / (var * var) - 3.0 if var > 0 else 0.0

        thresh_hi = mean + 3 * std
        thresh_lo = mean - 3 * std
        f[i, 23] = (x > thresh_hi).sum()
        f[i, 24] = (x < thresh_lo).sum()

        # max deviation from local median (window 5)
        max_dev = 0.0
        for j in range(64):
            lo = max(0, j - 2)
            hi = min(64, j + 3)
            med = np.median(x[lo:hi])
            dev = abs(x[j] - med)
            if dev > max_dev:
                max_dev = dev
        f[i, 25] = max_dev

        f[i, 26] = np.abs(fd).sum()
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    F = compute_features(X)
    rng = np.random.default_rng(SEED)

    # Standardize features on full training set
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    n, d = Z.shape
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, H, C, feat_mean[d], feat_std[d], W1, b1, W2, b2
    magic = 0x54534D4C  # TSML
    out = struct.pack("<4i", magic, d, H, C)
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
/* label-tsmlp inference: ./infer weights.bin in.rec N
 * 27 features -> 16 ReLU -> 2 softmax -> argmax. All float32 LE. */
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

static float median5(const unsigned char *x, int idx) {
    unsigned char v[5]; int c = 0;
    for (int i = idx - 2; i <= idx + 2; i++) {
        if (i >= 0 && i < 64) v[c++] = x[i];
    }
    for (int i = 1; i < c; i++) {
        unsigned char key = v[i]; int j = i - 1;
        while (j >= 0 && v[j] > key) { v[j + 1] = v[j]; j--; }
        v[j + 1] = key;
    }
    return (float)v[c / 2];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54534D4C) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 27 || H != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + 4L * (2L * d + (long)d * H + H + (long)H * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + d;
    const float *W1        = feat_std + d;
    const float *b1        = W1 + (long)d * H;
    const float *W2        = b1 + H;
    const float *b2        = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[27], hidden[16], scores[2];
    unsigned char xi[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *rec = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memcpy(xi, rec, 64);

        // Compute 27 features
        float sum = 0.0f, sum2 = 0.0f;
        unsigned char xmin = 255, xmax = 0;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            if (v < xmin) xmin = v;
            if (v > xmax) xmax = v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float d = (float)xi[j] - mean;
            sum2 += d * d;
        }
        float var = sum2 / 64.0f;
        float std = sqrtf(var) + 1e-8f;

        feat[0] = mean;
        feat[1] = std;
        feat[2] = (float)xmin;
        feat[3] = (float)xmax;
        feat[4] = (float)(xmax - xmin);

        float fd[63];
        float fd_sum = 0.0f, fd_sum2 = 0.0f, fd_maxabs = 0.0f;
        for (int j = 0; j < 63; j++) {
            fd[j] = (float)xi[j + 1] - (float)xi[j];
            fd_sum += fd[j];
            fd_sum2 += fd[j] * fd[j];
            float a = fabsf(fd[j]);
            if (a > fd_maxabs) fd_maxabs = a;
        }
        float fd_mean = fd_sum / 63.0f;
        float fd_var = fd_sum2 / 63.0f - fd_mean * fd_mean;
        if (fd_var < 0) fd_var = 0;
        feat[5] = fd_mean;
        feat[6] = sqrtf(fd_var);
        feat[7] = fd_maxabs;

        float sd_sum = 0.0f, sd_sum2 = 0.0f, sd_maxabs = 0.0f;
        for (int j = 0; j < 62; j++) {
            float v = fd[j + 1] - fd[j];
            sd_sum += v;
            sd_sum2 += v * v;
            float a = fabsf(v);
            if (a > sd_maxabs) sd_maxabs = a;
        }
        float sd_mean = sd_sum / 62.0f;
        float sd_var = sd_sum2 / 62.0f - sd_mean * sd_mean;
        if (sd_var < 0) sd_var = 0;
        feat[8] = sd_mean;
        feat[9] = sqrtf(sd_var);
        feat[10] = sd_maxabs;

        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += (float)xi[j];
        for (int j = 32; j < 64; j++) sum_second += (float)xi[j];
        feat[11] = sum_first / 32.0f;
        feat[12] = sum_second / 32.0f;
        feat[13] = feat[12] - feat[11];

        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = (float)xi[j] - mean;
        int zc = 0, zc1 = 0, zc2 = 0;
        for (int j = 0; j < 63; j++) {
            if (xc[j] * xc[j + 1] < 0) {
                zc++;
                if (j < 31) zc1++;
                else if (j >= 32) zc2++;
            }
        }
        feat[14] = (float)zc;
        feat[15] = (float)zc1;
        feat[16] = (float)zc2;
        feat[17] = (zc2 + 1.0f) / (zc1 + 1.0f);

        for (int li = 0; li < 3; li++) {
            int lag = (li == 0) ? 1 : (li == 1 ? 2 : 4);
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) num += xc[j] * xc[j + lag];
            feat[18 + li] = num / (var * (64 - lag));
        }

        float m3 = 0.0f, m4 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = xc[j];
            m3 += d * d * d;
            m4 += d * d * d * d;
        }
        m3 /= 64.0f; m4 /= 64.0f;
        feat[21] = (var > 0) ? m3 / (var * std) : 0.0f;
        feat[22] = (var > 0) ? m4 / (var * var) - 3.0f : 0.0f;

        float thresh_hi = mean + 3.0f * std;
        float thresh_lo = mean - 3.0f * std;
        int spike_hi = 0, spike_lo = 0;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            if (v > thresh_hi) spike_hi++;
            if (v < thresh_lo) spike_lo++;
        }
        feat[23] = (float)spike_hi;
        feat[24] = (float)spike_lo;

        float max_dev = 0.0f;
        for (int j = 0; j < 64; j++) {
            float med = median5(xi, j);
            float dev = fabsf((float)xi[j] - med);
            if (dev > max_dev) max_dev = dev;
        }
        feat[25] = max_dev;

        float tv = 0.0f;
        for (int j = 0; j < 63; j++) tv += fabsf(fd[j]);
        feat[26] = tv;

        // Standardize
        for (int j = 0; j < 27; j++) {
            feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }

        // Layer 1: feat[27] @ W1[27][16] + b1[16] -> ReLU
        for (int h = 0; h < 16; h++) {
            float acc = b1[h];
            for (int j = 0; j < 27; j++) acc += feat[j] * W1[(long)j * 16 + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        // Layer 2: hidden[16] @ W2[16][2] + b2[2]
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 16; h++) acc += hidden[h] * W2[(long)h * 2 + c];
            scores[c] = acc;
        }

        // Argmax
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```