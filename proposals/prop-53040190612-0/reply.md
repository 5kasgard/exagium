```hypothesis
Family: label-feat (handcrafted features + logistic regression). The anomaly task involves structured temporal patterns (spikes, level shifts, frequency changes) that are more easily captured by domain-specific features (statistics, differences, autocorrelation, low-frequency FFT magnitudes) than by a generic per-byte linear model. This family computes 12 fixed features per 64-sample window, normalizes them, and trains a linear classifier. It should beat label-linear on dev accuracy because the features directly target the anomaly types, while remaining extremely fast (no hidden layer, ~200 FLOPs/item). If dev accuracy does not exceed label-linear by at least 0.5%, the feature set is insufficient and the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (N, 64) uint8
    N, d = X.shape
    assert d == 64
    Xf = X.astype(np.float32)
    feats = np.zeros((N, 12), dtype=np.float32)
    for i in range(N):
        x = Xf[i]
        mean = x.mean()
        var = ((x - mean) ** 2).mean()
        feats[i, 0] = mean
        feats[i, 1] = var
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        diff = x[1:] - x[:-1]
        feats[i, 4] = np.abs(diff).sum()
        feats[i, 5] = (diff ** 2).sum()
        xc = x - mean
        denom = (xc ** 2).sum() + 1e-8
        feats[i, 6] = (xc[1:] * xc[:-1]).sum() / denom
        feats[i, 7] = (xc[2:] * xc[:-2]).sum() / denom
        for k in range(1, 5):
            n = np.arange(64, dtype=np.float32)
            cos = np.cos(2 * np.pi * k * n / 64)
            sin = np.sin(2 * np.pi * k * n / 64)
            real = (x * cos).sum()
            imag = -(x * sin).sum()
            feats[i, 7 + k] = math.sqrt(real * real + imag * imag)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    feats = compute_features(X)
    F = feats.shape[1]

    fmean = feats.mean(axis=0)
    fstd = feats.std(axis=0)
    fstd[fstd == 0] = 1.0
    feats_norm = (feats - fmean) / fstd

    n, _ = feats_norm.shape
    rng = np.random.default_rng(SEED)

    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = feats_norm[idx]
            yy = y[idx]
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
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x46454154  # "FEAT"
    out = struct.pack("<4i", magic, d, F, C)
    out += fmean.astype("<f4").tobytes()
    out += fstd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 12 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + (long)F * 4 * 2 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *fmean = (float *)(hd + 4);
    float *fstd = fmean + F;
    float *W = fstd + F;
    float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *norm = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;

        float var = 0.0f;
        float minv = xf[0], maxv = xf[0];
        for (int j = 0; j < 64; j++) {
            float diff = xf[j] - mean;
            var += diff * diff;
            if (xf[j] < minv) minv = xf[j];
            if (xf[j] > maxv) maxv = xf[j];
        }
        var /= 64.0f;

        float sum_abs_diff = 0.0f, sum_sq_diff = 0.0f;
        for (int j = 1; j < 64; j++) {
            float diff = xf[j] - xf[j-1];
            sum_abs_diff += fabsf(diff);
            sum_sq_diff += diff * diff;
        }

        float denom = 0.0f;
        for (int j = 0; j < 64; j++) {
            float xc = xf[j] - mean;
            denom += xc * xc;
        }
        denom += 1e-8f;
        float autocorr1 = 0.0f, autocorr2 = 0.0f;
        for (int j = 1; j < 64; j++) {
            autocorr1 += (xf[j] - mean) * (xf[j-1] - mean);
        }
        for (int j = 2; j < 64; j++) {
            autocorr2 += (xf[j] - mean) * (xf[j-2] - mean);
        }
        autocorr1 /= denom;
        autocorr2 /= denom;

        float fft_mag[4] = {0};
        for (int kk = 1; kk <= 4; kk++) {
            float real = 0.0f, imag = 0.0f;
            for (int n = 0; n < 64; n++) {
                float angle = 2.0f * M_PI * kk * n / 64.0f;
                real += xf[n] * cosf(angle);
                imag -= xf[n] * sinf(angle);
            }
            fft_mag[kk-1] = sqrtf(real * real + imag * imag);
        }

        feat[0] = mean;
        feat[1] = var;
        feat[2] = minv;
        feat[3] = maxv;
        feat[4] = sum_abs_diff;
        feat[5] = sum_sq_diff;
        feat[6] = autocorr1;
        feat[7] = autocorr2;
        for (int kk = 0; kk < 4; kk++) feat[8 + kk] = fft_mag[kk];

        for (int j = 0; j < F; j++) {
            norm[j] = (feat[j] - fmean[j]) / fstd[j];
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) {
                sum += norm[j] * W[(long)j * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```