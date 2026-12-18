```hypothesis
The anomaly task injects spikes, level shifts, and frequency changes into 64-sample sinusoids. These manifest as sudden large differences, offset changes, and altered periodicity. A small set of hand-crafted statistical features (mean, variance, min, max, range, mean/max absolute difference, zero crossings of derivative, autocorrelations at lags 1/2/4/8, high/low frequency energy, zero crossings of signal, mean absolute second derivative) captures these signatures. A logistic regression on these 16 features (label-stat) should match or beat label-linear accuracy with far fewer parameters (16*2 weights + 16*2 norm stats + 2 biases ≈ 100 floats) and lower CPU cost (≈500 FLOPs/item). If dev accuracy does not exceed label-linear, it suggests the raw-byte linear model already implicitly learns these statistics or that anomalies need more complex temporal modeling.
```

```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.1, 1e-4, 64, 600000, 100
F = 16  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: uint8 array length 64
    x = x.astype(np.float32)
    mean = x.mean()
    var = x.var()
    mn = x.min()
    mx = x.max()
    rng = mx - mn
    diff = np.abs(np.diff(x))
    mean_abs_diff = diff.mean()
    max_abs_diff = diff.max()
    deriv = np.diff(x)
    zero_cross_deriv = ((deriv[:-1] * deriv[1:]) < 0).sum()
    xc = x - mean
    denom = np.sum(xc**2)
    if denom == 0:
        ac1 = ac2 = ac4 = ac8 = 0.0
    else:
        ac1 = np.sum(xc[1:] * xc[:-1]) / denom
        ac2 = np.sum(xc[2:] * xc[:-2]) / denom
        ac4 = np.sum(xc[4:] * xc[:-4]) / denom
        ac8 = np.sum(xc[8:] * xc[:-8]) / denom
    # high frequency energy: variance of x[i] - 0.5*(x[i-1]+x[i+1])
    if len(x) >= 3:
        high = x[1:-1] - 0.5*(x[:-2] + x[2:])
        high_var = high.var()
        # low frequency energy: variance of moving average
        low = (x[:-2] + x[1:-1] + x[2:]) / 3.0
        low_var = low.var()
        # mean absolute second derivative
        second_deriv = np.diff(deriv)
        mean_abs_second = np.abs(second_deriv).mean()
    else:
        high_var = low_var = mean_abs_second = 0.0
    zero_cross_signal = ((xc[:-1] * xc[1:]) < 0).sum()
    return np.array([mean, var, mn, mx, rng, mean_abs_diff, max_abs_diff,
                     zero_cross_deriv, ac1, ac2, ac4, ac8, high_var, low_var,
                     zero_cross_signal, mean_abs_second], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # compute features
    feat = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        feat[i] = compute_features(X_bytes[i])
    # normalize features
    feat_mean = feat.mean(axis=0)
    feat_std = feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    feat_norm = (feat - feat_mean) / feat_std
    # train logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = feat_norm[idx], y[idx]
            # softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            # gradients
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # write weights.bin
    # magic "STAT" = 0x53544154, F, C, feature_mean[F], feature_std[F], W[F*C], b[C]
    out = struct.pack("<3I", 0x53544154, F, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-stat: statistical features + logistic regression */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define F 16
#define C 2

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

    // 1. mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0f;

    // 2. variance, 3. min, 4. max
    float var = 0.0f, mn = 255.0f, mx = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        var += d * d;
        if (xf[i] < mn) mn = xf[i];
        if (xf[i] > mx) mx = xf[i];
    }
    var /= 64.0f;
    float rng = mx - mn;

    // 5. mean_abs_diff, 6. max_abs_diff, 7. zero_cross_deriv
    float mean_abs_diff = 0.0f, max_abs_diff = 0.0f;
    float deriv[63];
    for (int i = 0; i < 63; i++) {
        float d = xf[i+1] - xf[i];
        deriv[i] = d;
        float ad = fabsf(d);
        mean_abs_diff += ad;
        if (ad > max_abs_diff) max_abs_diff = ad;
    }
    mean_abs_diff /= 63.0f;
    int zero_cross_deriv = 0;
    for (int i = 0; i < 62; i++) {
        if (deriv[i] * deriv[i+1] < 0.0f) zero_cross_deriv++;
    }

    // 8-11. autocorrelations at lags 1,2,4,8
    float xc[64];
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) {
        xc[i] = xf[i] - mean;
        denom += xc[i] * xc[i];
    }
    float ac1=0, ac2=0, ac4=0, ac8=0;
    if (denom > 0.0f) {
        for (int i = 1; i < 64; i++) ac1 += xc[i] * xc[i-1];
        for (int i = 2; i < 64; i++) ac2 += xc[i] * xc[i-2];
        for (int i = 4; i < 64; i++) ac4 += xc[i] * xc[i-4];
        for (int i = 8; i < 64; i++) ac8 += xc[i] * xc[i-8];
        ac1 /= denom; ac2 /= denom; ac4 /= denom; ac8 /= denom;
    }

    // 12. high_var, 13. low_var, 14. mean_abs_second_deriv
    float high_var = 0.0f, low_var = 0.0f, mean_abs_second = 0.0f;
    if (64 >= 3) {
        float high[62], low[62], second[62];
        for (int i = 1; i < 63; i++) {
            high[i-1] = xf[i] - 0.5f * (xf[i-1] + xf[i+1]);
            low[i-1] = (xf[i-1] + xf[i] + xf[i+1]) / 3.0f;
            second[i-1] = (xf[i+1] - xf[i]) - (xf[i] - xf[i-1]); // x[i+1] - 2*x[i] + x[i-1]
        }
        // variance of high
        float high_mean = 0.0f, low_mean = 0.0f;
        for (int i = 0; i < 62; i++) {
            high_mean += high[i];
            low_mean += low[i];
        }
        high_mean /= 62.0f; low_mean /= 62.0f;
        for (int i = 0; i < 62; i++) {
            float dh = high[i] - high_mean;
            float dl = low[i] - low_mean;
            high_var += dh * dh;
            low_var += dl * dl;
            mean_abs_second += fabsf(second[i]);
        }
        high_var /= 62.0f;
        low_var /= 62.0f;
        mean_abs_second /= 62.0f;
    }

    // 15. zero_cross_signal
    int zero_cross_signal = 0;
    for (int i = 0; i < 63; i++) {
        if (xc[i] * xc[i+1] < 0.0f) zero_cross_signal++;
    }

    feat[0] = mean;
    feat[1] = var;
    feat[2] = mn;
    feat[3] = mx;
    feat[4] = rng;
    feat[5] = mean_abs_diff;
    feat[6] = max_abs_diff;
    feat[7] = (float)zero_cross_deriv;
    feat[8] = ac1;
    feat[9] = ac2;
    feat[10] = ac4;
    feat[11] = ac8;
    feat[12] = high_var;
    feat[13] = low_var;
    feat[14] = (float)zero_cross_signal;
    feat[15] = mean_abs_second;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 12 || hd[0] != 0x53544154 || hd[1] != F || hd[2] != C) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    float *fmean = (float *)(hd + 3);
    float *fstd  = fmean + F;
    float *W     = fstd + F;
    float *bias  = W + F * C;
    long expected = 12 + (long)F * 4 * 2 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[F], scores[C];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // normalize
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - fmean[f]) / fstd[f];
        // compute scores
        for (int c = 0; c < C; c++) {
            float sum = bias[c];
            for (int f = 0; f < F; f++) sum += feat[f] * W[f * C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```