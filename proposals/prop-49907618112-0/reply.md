```hypothesis
Family: label-temporal (linear on engineered temporal features).
Why: The anomaly types (spike, level shift, frequency change) manifest in global temporal statistics (mean shift, max diff, zero-crossing rate, autocorrelation) that per-byte linear models must approximate with 64 separate weights. A compact feature vector (10 stats) captures these directly, giving higher accuracy with far fewer parameters and lower inference cost.
Failure signal: Dev accuracy ≤ label-linear baseline, or inference cost per item not significantly lower.
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D50  # "TEMP"
F = 10  # number of engineered features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_bytes):  # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    # convert to float32 in [-4, 4]
    X = (X_bytes.astype(np.float32) * (8.0 / 255.0)) - 4.0
    feats = np.empty((n, F), dtype=np.float32)
    half = 32
    for i in range(n):
        x = X[i]
        mu = x.mean()
        sd = x.std()
        feats[i, 0] = mu
        feats[i, 1] = sd
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        first = x[:half]
        second = x[half:]
        feats[i, 4] = first.mean() - second.mean()
        feats[i, 5] = first.std() - second.std()
        diff = x[1:] - x[:-1]
        ad = np.abs(diff)
        feats[i, 6] = ad.max()
        feats[i, 7] = ad.mean()
        # zero crossing rate of (x - mu)
        xc = x - mu
        zc = ((xc[:-1] * xc[1:]) < 0).sum()
        feats[i, 8] = zc / 63.0
        # autocorr lag 1
        if sd > 1e-6:
            feats[i, 9] = np.sum(xc[:-1] * xc[1:]) / (sd * sd * 63.0)
        else:
            feats[i, 9] = 0.0
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    feats = compute_features(X_bytes)
    f_mean = feats.mean(axis=0).astype(np.float32)
    f_std = feats.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = ((feats - f_mean) / f_std).astype(np.float32)

    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    # Xavier init for linear
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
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
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, F, H=0, C, f_mean[F], f_std[F], W[F*C], b[C]
    out = struct.pack("<4i", MAGIC, F, 0, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C != 2 || F != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (F * 2 + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(hd + 4);
    const float *f_std  = f_mean + F;
    const float *W      = f_std + F;
    const float *b      = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert bytes to float in [-4,4]
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        // compute 10 features
        float sum = 0.0f, sum2 = 0.0f;
        float minv = xf[0], maxv = xf[0];
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mu = sum / 64.0f;
        float sd = sqrtf(fmaxf(0.0f, sum2 / 64.0f - mu * mu));

        float sum_first = 0.0f, sum2_first = 0.0f;
        float sum_second = 0.0f, sum2_second = 0.0f;
        for (int j = 0; j < 32; j++) {
            float v = xf[j];
            sum_first += v; sum2_first += v * v;
        }
        for (int j = 32; j < 64; j++) {
            float v = xf[j];
            sum_second += v; sum2_second += v * v;
        }
        float mu_f = sum_first / 32.0f;
        float mu_s = sum_second / 32.0f;
        float sd_f = sqrtf(fmaxf(0.0f, sum2_first / 32.0f - mu_f * mu_f));
        float sd_s = sqrtf(fmaxf(0.0f, sum2_second / 32.0f - mu_s * mu_s));

        float max_abs_diff = 0.0f, sum_abs_diff = 0.0f;
        float zc_num = 0.0f, ac_num = 0.0f;
        float xc_prev = xf[0] - mu;
        for (int j = 1; j < 64; j++) {
            float xc_curr = xf[j] - mu;
            float diff = xf[j] - xf[j-1];
            float ad = fabsf(diff);
            if (ad > max_abs_diff) max_abs_diff = ad;
            sum_abs_diff += ad;
            if (xc_prev * xc_curr < 0.0f) zc_num += 1.0f;
            ac_num += xc_prev * xc_curr;
            xc_prev = xc_curr;
        }
        float mean_abs_diff = sum_abs_diff / 63.0f;
        float zero_cross_rate = zc_num / 63.0f;
        float autocorr = (sd > 1e-6f) ? ac_num / (sd * sd * 63.0f) : 0.0f;

        feat[0] = mu; feat[1] = sd; feat[2] = minv; feat[3] = maxv;
        feat[4] = mu_f - mu_s; feat[5] = sd_f - sd_s;
        feat[6] = max_abs_diff; feat[7] = mean_abs_diff;
        feat[8] = zero_cross_rate; feat[9] = autocorr;

        // standardize and linear score
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < F; f++) {
            float z = (feat[f] - f_mean[f]) / f_std[f];
            score[0] += z * W[f * C + 0];
            score[1] += z * W[f * C + 1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```