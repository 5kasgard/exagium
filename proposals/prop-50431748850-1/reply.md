```hypothesis
Family: label-featlinear. Anomaly windows are 64-sample quantized sinusoids; injected anomalies (spike, level shift, frequency change) manifest as deviations in statistical moments, local variability, and spectral shape. A fixed set of 12 handcrafted features (mean, std, range, mean abs diff, zero crossings, autocorrelations, spike counts, second-diff energy) summarizes each window far more compactly than 64 raw bytes. A tiny linear model on these features should match or beat label-linear's accuracy while using ~10x fewer multiply-adds per item. If dev accuracy does not exceed label-linear, the feature set is insufficient.
```
```python
"""label-featlinear: linear model on handcrafted features from 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x46454154, n_feat, n_class; float32 feat_mean[n_feat], feat_std[n_feat], W[n_feat][n_class], b[n_class]."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # "FEAT"
N_FEAT = 12

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: uint8[64] -> float64[12]
    xd = x.astype(np.float64)
    mean = xd.mean()
    std = xd.std()
    if std == 0:
        std = 1.0
    xc = xd - mean
    f = np.zeros(N_FEAT, dtype=np.float64)
    f[0] = mean
    f[1] = std
    f[2] = xd.max()
    f[3] = xd.min()
    f[4] = f[2] - f[3]  # range
    # mean absolute first difference
    diff1 = np.abs(xd[1:] - xd[:-1])
    f[5] = diff1.mean()
    # zero crossings of centered signal
    signs = np.sign(xc)
    zero_cross = np.sum(signs[1:] * signs[:-1] < 0)
    f[6] = zero_cross
    # autocorrelation lag 1 and 2
    denom = np.sum(xc**2)
    if denom > 0:
        f[7] = np.sum(xc[1:] * xc[:-1]) / denom
        f[8] = np.sum(xc[2:] * xc[:-2]) / denom
    else:
        f[7] = 0.0
        f[8] = 0.0
    # spike counts beyond 3 sigma
    f[9] = np.sum(xd > mean + 3 * std)
    f[10] = np.sum(xd < mean - 3 * std)
    # second difference energy
    diff2 = xd[2:] - 2 * xd[1:-1] + xd[:-2]
    f[11] = np.mean(diff2**2)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # compute features
    F = np.zeros((n, N_FEAT), dtype=np.float64)
    for i in range(n):
        F[i] = compute_features(X_bytes[i])
    # normalize features
    feat_mean = F.mean(axis=0)
    feat_std = F.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = ((F - feat_mean) / feat_std).astype(np.float32)
    # train linear model (logistic regression) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # export
    out = struct.pack("<4i", MAGIC, N_FEAT, 0, C)  # H=0 for linear
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-featlinear infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(0x46454154), n_feat, H(=0), n_class; float32 feat_mean[n_feat], feat_std[n_feat], W[n_feat][n_class], b[n_class]. */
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

/* compute 12 features from 64 uint8 bytes into double array */
static void compute_features(const unsigned char *x, double *feat) {
    double xd[64];
    double sum = 0.0;
    for (int i = 0; i < 64; i++) {
        xd[i] = (double)x[i];
        sum += xd[i];
    }
    double mean = sum / 64.0;
    double var = 0.0;
    for (int i = 0; i < 64; i++) {
        double d = xd[i] - mean;
        var += d * d;
    }
    double std = sqrt(var / 64.0);
    if (std == 0.0) std = 1.0;
    double minv = xd[0], maxv = xd[0];
    for (int i = 1; i < 64; i++) {
        if (xd[i] < minv) minv = xd[i];
        if (xd[i] > maxv) maxv = xd[i];
    }
    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;
    feat[4] = maxv - minv;  // range
    // mean absolute first difference
    double mad_sum = 0.0;
    for (int i = 1; i < 64; i++) mad_sum += fabs(xd[i] - xd[i-1]);
    feat[5] = mad_sum / 63.0;
    // zero crossings of centered signal
    int zero_cross = 0;
    double prev_sign = (xd[0] - mean) >= 0 ? 1.0 : -1.0;
    for (int i = 1; i < 64; i++) {
        double cur_sign = (xd[i] - mean) >= 0 ? 1.0 : -1.0;
        if (cur_sign * prev_sign < 0) zero_cross++;
        prev_sign = cur_sign;
    }
    feat[6] = (double)zero_cross;
    // autocorrelation lag 1 and 2
    double denom = 0.0;
    for (int i = 0; i < 64; i++) {
        double d = xd[i] - mean;
        denom += d * d;
    }
    if (denom > 0) {
        double num1 = 0.0, num2 = 0.0;
        for (int i = 1; i < 64; i++) num1 += (xd[i] - mean) * (xd[i-1] - mean);
        for (int i = 2; i < 64; i++) num2 += (xd[i] - mean) * (xd[i-2] - mean);
        feat[7] = num1 / denom;
        feat[8] = num2 / denom;
    } else {
        feat[7] = 0.0;
        feat[8] = 0.0;
    }
    // spike counts beyond 3 sigma
    int spike_high = 0, spike_low = 0;
    double thresh_high = mean + 3.0 * std;
    double thresh_low = mean - 3.0 * std;
    for (int i = 0; i < 64; i++) {
        if (xd[i] > thresh_high) spike_high++;
        if (xd[i] < thresh_low) spike_low++;
    }
    feat[9] = (double)spike_high;
    feat[10] = (double)spike_low;
    // second difference energy
    double diff2_sum = 0.0;
    for (int i = 2; i < 64; i++) {
        double d2 = xd[i] - 2.0 * xd[i-1] + xd[i-2];
        diff2_sum += d2 * d2;
    }
    feat[11] = diff2_sum / 62.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C < 1 || C > 256 || n_feat != 12) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + 4L * (2 * n_feat + (long)n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + n_feat;
    const float *W = feat_std + n_feat;
    const float *b = W + (long)n_feat * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat[12];
    float scores[256];  // max classes 256
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // normalize and compute scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < n_feat; f++) {
            float x_norm = (float)((feat[f] - feat_mean[f]) / feat_std[f]);
            for (int c = 0; c < C; c++) scores[c] += x_norm * W[(long)f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```