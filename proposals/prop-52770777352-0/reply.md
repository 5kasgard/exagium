```hypothesis
Family: label-featlog. Logistic regression on 17 handcrafted features (mean, std, max, min, first/second difference stats, spike count, autocorrelation lags 1-2, DFT magnitudes at 4 frequencies). Anomalies (spike, level shift, frequency change) directly affect these features, so a linear model on them should outperform raw-byte linear baseline. Failure would show if anomalies are too subtle for these statistics or if feature distributions overlap heavily between classes.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 200
SAMPLES = 600000


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(buf):
    arr = np.frombuffer(buf, dtype=np.uint8).astype(np.float32)
    x = (arr / 255.0) * 8.0 - 4.0
    feats = []
    mean = x.mean()
    std = x.std()
    feats.append(mean)
    feats.append(std)
    feats.append(x.max())
    feats.append(x.min())
    diff1 = x[1:] - x[:-1]
    feats.append(diff1.mean())
    feats.append(diff1.std())
    feats.append(np.abs(diff1).max())
    diff2 = diff1[1:] - diff1[:-1]
    feats.append(diff2.mean())
    feats.append(diff2.std())
    feats.append(np.abs(diff2).max())
    if std > 0:
        spikes = np.sum(np.abs(x - mean) > 3 * std)
    else:
        spikes = 0
    feats.append(float(spikes))
    if std > 0:
        x_norm = (x - mean) / std
        ac1 = np.corrcoef(x_norm[:-1], x_norm[1:])[0, 1]
        ac2 = np.corrcoef(x_norm[:-2], x_norm[2:])[0, 1]
    else:
        ac1 = 0.0
        ac2 = 0.0
    feats.append(float(ac1))
    feats.append(float(ac2))
    N = 64
    for k in [1, 2, 3, 4]:
        real = 0.0
        imag = 0.0
        for n in range(N):
            angle = 2 * np.pi * k * n / N
            real += x[n] * np.cos(angle)
            imag -= x[n] * np.sin(angle)
        mag = np.sqrt(real * real + imag * imag)
        feats.append(float(mag))
    return np.array(feats, dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    X_list = [extract_features(rec) for rec in train_in]
    X = np.stack(X_list)
    y = np.array([r[0] for r in train_key], dtype=np.int64)
    n, F = X.shape
    C = card["classes"]
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    X = (X - mean) / std
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    t = 0
    max_epochs = min(EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            logits = xb @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad = probs
            grad[np.arange(len(yb)), yb] -= 1.0
            grad /= len(yb)
            gW = xb.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            t += 1
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * (gW * gW)
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * (gb * gb)
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + eps)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + eps)
    magic = 0x46454C46
    out = struct.pack("<3I", magic, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

#define F 17
#define C 2

static void extract_features(const unsigned char *buf, float *feats) {
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (buf[i] / 255.0f) * 8.0f - 4.0f;
    }
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    float var = 0.0f;
    float maxv = x[0], minv = x[0];
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d*d;
        if (x[i] > maxv) maxv = x[i];
        if (x[i] < minv) minv = x[i];
    }
    float std = sqrtf(var / 64.0f);
    feats[0] = mean;
    feats[1] = std;
    feats[2] = maxv;
    feats[3] = minv;
    float diff1[63];
    for (int i = 0; i < 63; i++) diff1[i] = x[i+1] - x[i];
    float mean_d1 = 0.0f, max_abs_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        mean_d1 += diff1[i];
        float ad = fabsf(diff1[i]);
        if (ad > max_abs_d1) max_abs_d1 = ad;
    }
    mean_d1 /= 63.0f;
    float var_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = diff1[i] - mean_d1;
        var_d1 += d*d;
    }
    float std_d1 = sqrtf(var_d1 / 63.0f);
    feats[4] = mean_d1;
    feats[5] = std_d1;
    feats[6] = max_abs_d1;
    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff1[i+1] - diff1[i];
    float mean_d2 = 0.0f, max_abs_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        mean_d2 += diff2[i];
        float ad = fabsf(diff2[i]);
        if (ad > max_abs_d2) max_abs_d2 = ad;
    }
    mean_d2 /= 62.0f;
    float var_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = diff2[i] - mean_d2;
        var_d2 += d*d;
    }
    float std_d2 = sqrtf(var_d2 / 62.0f);
    feats[7] = mean_d2;
    feats[8] = std_d2;
    feats[9] = max_abs_d2;
    int spikes = 0;
    if (std > 0.0f) {
        for (int i = 0; i < 64; i++) {
            if (fabsf(x[i] - mean) > 3.0f * std) spikes++;
        }
    }
    feats[10] = (float)spikes;
    float ac1 = 0.0f, ac2 = 0.0f;
    if (std > 0.0f) {
        float x_norm[64];
        for (int i = 0; i < 64; i++) x_norm[i] = (x[i] - mean) / std;
        float num = 0.0f, den1 = 0.0f, den2 = 0.0f;
        for (int i = 0; i < 63; i++) {
            num += x_norm[i] * x_norm[i+1];
            den1 += x_norm[i] * x_norm[i];
            den2 += x_norm[i+1] * x_norm[i+1];
        }
        if (den1 > 0 && den2 > 0) ac1 = num / sqrtf(den1 * den2);
        num = 0.0f; den1 = 0.0f; den2 = 0.0f;
        for (int i = 0; i < 62; i++) {
            num += x_norm[i] * x_norm[i+2];
            den1 += x_norm[i] * x_norm[i];
            den2 += x_norm[i+2] * x_norm[i+2];
        }
        if (den1 > 0 && den2 > 0) ac2 = num / sqrtf(den1 * den2);
    }
    feats[11] = ac1;
    feats[12] = ac2;
    const float PI = 3.14159265358979323846f;
    for (int k = 1; k <= 4; k++) {
        float real = 0.0f, imag = 0.0f;
        for (int n = 0; n < 64; n++) {
            float angle = 2.0f * PI * k * n / 64.0f;
            real += x[n] * cosf(angle);
            imag -= x[n] * sinf(angle);
        }
        float mag = sqrtf(real*real + imag*imag);
        feats[13 + (k-1)] = mag;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454C46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F_read = hd[1], C_read = hd[2];
    if (F_read != F || C_read != C) { fprintf(stderr, "unexpected F or C\n"); return 3; }
    long expected = 12 + 4L*F + 4L*F + 4L*F*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *mean = (float*)(hd + 3);
    float *std = mean + F;
    float *W = std + F;
    float *bias = W + F*C;
    unsigned char *x = NULL;
    long N = atol(argv[3]);
    if (N > 0) {
        x = slurp(argv[2], &nx);
    }
    long pos = 0;
    float feats[F];
    float logits[C];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feats);
        for (int j = 0; j < F; j++) {
            feats[j] = (feats[j] - mean[j]) / std[j];
        }
        for (int c = 0; c < C; c++) {
            float sum = bias[c];
            for (int j = 0; j < F; j++) {
                sum += feats[j] * W[j*C + c];
            }
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```