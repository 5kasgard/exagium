```hypothesis
The spec-mlp family computes 16 handcrafted features (mean, std, max deviation, first differences, autocorrelations at lags 1/2/4/8, and Goertzel magnitudes at 8 frequencies) from each 64-sample window, then feeds them to a 16-unit ReLU MLP. These features directly target the three anomaly types: spikes (max diff), level shifts (mean, autocorr), and frequency changes (Goertzel bins). The model is tiny (≈300 params) so inference stays well under 10k instructions. If dev accuracy does not reach ~0.97, the feature set is missing key discriminants.
```
```python
import json, math, struct, sys

import numpy as np

HIDDEN = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(window):
    x = np.frombuffer(window, dtype=np.uint8).astype(np.float32)
    x = x * (8.0 / 255.0) - 4.0
    n = len(x)
    feats = []
    mean = x.mean()
    feats.append(mean)
    std = x.std()
    feats.append(std if std > 1e-6 else 1.0)
    feats.append(np.max(np.abs(x - mean)))
    diff = np.diff(x)
    feats.append(np.max(np.abs(diff)))
    feats.append(np.mean(np.abs(diff)))
    xc = x - mean
    var = np.sum(xc * xc)
    for lag in (1, 2, 4, 8):
        if lag < n:
            corr = np.sum(xc[lag:] * xc[:-lag]) / (var + 1e-12)
        else:
            corr = 0.0
        feats.append(corr)
    for k in range(8):
        omega = 2.0 * math.pi * k / n
        cos_w = math.cos(omega)
        sin_w = math.sin(omega)
        s0 = s1 = 0.0
        for val in x:
            s2 = val + 2.0 * cos_w * s1 - s0
            s0, s1 = s1, s2
        real = s1 - s0 * cos_w
        imag = s0 * sin_w
        feats.append(math.sqrt(real * real + imag * imag))
    return np.array(feats, dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_bytes)
    C = card["classes"]

    feats = np.zeros((n, 16), dtype=np.float32)
    for i, w in enumerate(X_bytes):
        feats[i] = compute_features(w)

    f_mean = feats.mean(axis=0)
    f_std = feats.std(axis=0)
    f_std[f_std < 1e-6] = 1.0
    feats_norm = (feats - f_mean) / f_std

    rng = np.random.default_rng(SEED)
    W1 = rng.normal(0, math.sqrt(2.0 / 16), (16, HIDDEN)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def grad_softmax_ce(logits, y):
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs / len(y)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch, y_batch = feats_norm[idx], y[idx]
            h = x_batch @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = grad_softmax_ce(logits, y_batch)
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            grad_h = g @ W2.T
            grad_h[h <= 0] = 0
            grad_W1 = x_batch.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m = m * 0.9 + 0.1 * gr
                v = v * 0.999 + 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                state[i] = (m, v)

    magic = 0x53504543  # "SPEC"
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<4i", magic, 16, HIDDEN, C))
        f.write(f_mean.astype("<f4").tobytes())
        f.write(f_std.astype("<f4").tobytes())
        f.write(W1.astype("<f4").tobytes())
        f.write(b1.astype("<f4").tobytes())
        f.write(W2.astype("<f4").tobytes())
        f.write(b2.astype("<f4").tobytes())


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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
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

static const float cos_table[8] = {
    1.0f,
    0.9951847266721969f,
    0.9807852804032304f,
    0.9569403357322088f,
    0.9238795325112867f,
    0.881921264348355f,
    0.8314696123025452f,
    0.773010453362737f
};
static const float sin_table[8] = {
    0.0f,
    0.0980171403295606f,
    0.19509032201612825f,
    0.2902846772544623f,
    0.3826834323650898f,
    0.47139673682599764f,
    0.5555702330196022f,
    0.6343932841636455f
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != 0x53504543) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_features = hd[1], hidden = hd[2], classes = hd[3];
    if (n_features != 16 || hidden != 16 || classes != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2*n_features + n_features*hidden + hidden + hidden*classes + classes);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 4);
    const float *f_std = f_mean + n_features;
    const float *W1 = f_std + n_features;
    const float *b1 = W1 + n_features * hidden;
    const float *W2 = b1 + hidden;
    const float *b2 = W2 + hidden * classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], hidden_buf[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float sig[64];
        for (int j = 0; j < 64; j++) sig[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += sig[j];
        mean /= 64.0f;
        feat[0] = mean;

        float var = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = sig[j] - mean;
            var += d * d;
        }
        var /= 64.0f;
        float std = sqrtf(var);
        feat[1] = (std > 1e-6f) ? std : 1.0f;

        float max_dev = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = fabsf(sig[j] - mean);
            if (d > max_dev) max_dev = d;
        }
        feat[2] = max_dev;

        float max_diff = 0.0f, sum_abs_diff = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d = fabsf(sig[j] - sig[j-1]);
            sum_abs_diff += d;
            if (d > max_diff) max_diff = d;
        }
        feat[3] = max_diff;
        feat[4] = sum_abs_diff / 63.0f;

        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = sig[j] - mean;
        float var_sum = 0.0f;
        for (int j = 0; j < 64; j++) var_sum += xc[j] * xc[j];
        int lags[4] = {1,2,4,8};
        for (int li = 0; li < 4; li++) {
            int lag = lags[li];
            float corr = 0.0f;
            for (int j = lag; j < 64; j++) corr += xc[j] * xc[j-lag];
            feat[5+li] = (var_sum > 1e-12f) ? corr / var_sum : 0.0f;
        }

        for (int kk = 0; kk < 8; kk++) {
            float cos_w = cos_table[kk], sin_w = sin_table[kk];
            float s0 = 0.0f, s1 = 0.0f;
            for (int j = 0; j < 64; j++) {
                float s2 = sig[j] + 2.0f * cos_w * s1 - s0;
                s0 = s1; s1 = s2;
            }
            float real = s1 - s0 * cos_w;
            float imag = s0 * sin_w;
            feat[9+kk] = sqrtf(real*real + imag*imag);
        }

        for (int j = 0; j < n_features; j++)
            feat[j] = (feat[j] - f_mean[j]) / f_std[j];

        for (int h = 0; h < hidden; h++) {
            float sum = b1[h];
            for (int j = 0; j < n_features; j++)
                sum += feat[j] * W1[j * hidden + h];
            hidden_buf[h] = (sum > 0.0f) ? sum : 0.0f;
        }

        for (int c = 0; c < classes; c++) {
            float sum = b2[c];
            for (int h = 0; h < hidden; h++)
                sum += hidden_buf[h] * W2[h * classes + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < classes; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```