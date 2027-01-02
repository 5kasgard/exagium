```hypothesis
Family: label-featlog2 (feature-based logistic regression). Handcrafted features (mean, std, differences, zero-crossings, autocorrelations) capture spike, level shift, and frequency change anomalies better than raw-byte linear model. Logistic regression on 16 features is extremely fast at inference. If dev accuracy does not exceed label-linear, the feature set is insufficient for this anomaly type.
```

```python
"""Feature-based logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: (n, 64) uint8
    n = x.shape[0]
    xf = x.astype(np.float32) - 127.5  # center at original zero
    feats = np.zeros((n, 16), dtype=np.float32)
    # 0: mean
    feats[:, 0] = xf.mean(axis=1)
    # 1: std
    feats[:, 1] = xf.std(axis=1)
    # 2: max
    feats[:, 2] = xf.max(axis=1)
    # 3: min
    feats[:, 3] = xf.min(axis=1)
    # first differences
    diff = xf[:, 1:] - xf[:, :-1]  # (n, 63)
    adiff = np.abs(diff)
    # 4: mean abs diff
    feats[:, 4] = adiff.mean(axis=1)
    # 5: std diff
    feats[:, 5] = diff.std(axis=1)
    # 6: max abs diff
    feats[:, 6] = adiff.max(axis=1)
    # 7: zero crossings of centered signal
    signs = np.sign(xf)
    # avoid zeros: treat zero as positive? but centered signal rarely exactly zero.
    # count sign changes
    zc = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1)
    feats[:, 7] = zc.astype(np.float32)
    # second differences
    diff2 = xf[:, 2:] - 2 * xf[:, 1:-1] + xf[:, :-2]  # (n, 62)
    adiff2 = np.abs(diff2)
    # 8: mean abs second diff
    feats[:, 8] = adiff2.mean(axis=1)
    # 9: std second diff
    feats[:, 9] = diff2.std(axis=1)
    # 10: max abs second diff
    feats[:, 10] = adiff2.max(axis=1)
    # autocorrelations at lags 1,2,3,4
    for lag in range(1, 5):
        # autocorr = sum((x-mean)*(x_lag-mean)) / sum((x-mean)^2)
        xm = xf - feats[:, 0:1]
        num = (xm[:, :-lag] * xm[:, lag:]).sum(axis=1)
        den = (xm * xm).sum(axis=1) + 1e-8
        feats[:, 10 + lag] = num / den
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # compute features
    F = compute_features(X_bytes)
    # normalize features using training statistics
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0) + 1e-8
    F_norm = (F - f_mean) / f_std
    # split last 20% for validation (tuning split)
    split = int(0.8 * n)
    idx = np.arange(n)
    # we don't actually grid-search; we just train on all data with fixed hyperparams.
    # but we keep the split for potential early stopping? Not used.
    rng = np.random.default_rng(SEED)
    # logistic regression weights: (16, C)
    W = (rng.uniform(-1, 1, (16, C)) * math.sqrt(6.0 / 16)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            z = F_norm[idx_batch]
            yy = y[idx_batch]
            # forward
            scores = z @ W + b
            # softmax
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            # gradient
            grad = probs
            grad[np.arange(len(yy)), yy] -= 1.0
            grad /= len(yy)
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
    # pack weights
    # magic: 0x54414546 ("FEAT" little-endian)
    magic = 0x54414546
    out = struct.pack("<4i", magic, 16, C, 2)  # last 2 is version? not needed, but we can put n_features, n_classes, dummy
    # Actually we need: magic, n_features, n_classes, then feature means, feature stds, W, b
    # We'll use: magic, n_features, n_classes, 0 (reserved)
    out = struct.pack("<4i", magic, 16, C, 0)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Feature-based logistic regression inference for anomaly detection.
 * ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class index). */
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

static void compute_features(const unsigned char *x, float *feat, const float *f_mean, const float *f_std) {
    // x: 64 bytes
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i] - 127.5f;
    // 0: mean
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += xf[i];
    float mean = sum / 64.0f;
    feat[0] = mean;
    // 1: std
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = xf[i] - mean; var += d * d; }
    feat[1] = sqrtf(var / 64.0f);
    // 2: max, 3: min
    float mx = xf[0], mn = xf[0];
    for (int i = 1; i < 64; i++) { if (xf[i] > mx) mx = xf[i]; if (xf[i] < mn) mn = xf[i]; }
    feat[2] = mx; feat[3] = mn;
    // first differences
    float diff[63], adiff[63];
    for (int i = 0; i < 63; i++) { diff[i] = xf[i+1] - xf[i]; adiff[i] = fabsf(diff[i]); }
    // 4: mean abs diff
    float sum_adiff = 0.0f; for (int i = 0; i < 63; i++) sum_adiff += adiff[i];
    feat[4] = sum_adiff / 63.0f;
    // 5: std diff
    float mean_diff = 0.0f; for (int i = 0; i < 63; i++) mean_diff += diff[i]; mean_diff /= 63.0f;
    float var_diff = 0.0f; for (int i = 0; i < 63; i++) { float d = diff[i] - mean_diff; var_diff += d * d; }
    feat[5] = sqrtf(var_diff / 63.0f);
    // 6: max abs diff
    float max_adiff = adiff[0]; for (int i = 1; i < 63; i++) if (adiff[i] > max_adiff) max_adiff = adiff[i];
    feat[6] = max_adiff;
    // 7: zero crossings of centered signal
    int zc = 0;
    for (int i = 1; i < 64; i++) {
        float s1 = (xf[i-1] >= 0) ? 1.0f : -1.0f;
        float s2 = (xf[i] >= 0) ? 1.0f : -1.0f;
        if (s1 * s2 < 0) zc++;
    }
    feat[7] = (float)zc;
    // second differences
    float diff2[62], adiff2[62];
    for (int i = 0; i < 62; i++) { diff2[i] = xf[i+2] - 2*xf[i+1] + xf[i]; adiff2[i] = fabsf(diff2[i]); }
    // 8: mean abs second diff
    float sum_adiff2 = 0.0f; for (int i = 0; i < 62; i++) sum_adiff2 += adiff2[i];
    feat[8] = sum_adiff2 / 62.0f;
    // 9: std second diff
    float mean_diff2 = 0.0f; for (int i = 0; i < 62; i++) mean_diff2 += diff2[i]; mean_diff2 /= 62.0f;
    float var_diff2 = 0.0f; for (int i = 0; i < 62; i++) { float d = diff2[i] - mean_diff2; var_diff2 += d * d; }
    feat[9] = sqrtf(var_diff2 / 62.0f);
    // 10: max abs second diff
    float max_adiff2 = adiff2[0]; for (int i = 1; i < 62; i++) if (adiff2[i] > max_adiff2) max_adiff2 = adiff2[i];
    feat[10] = max_adiff2;
    // autocorrelations at lags 1,2,3,4
    float xm[64];
    for (int i = 0; i < 64; i++) xm[i] = xf[i] - mean;
    float den = 0.0f; for (int i = 0; i < 64; i++) den += xm[i] * xm[i]; den += 1e-8f;
    for (int lag = 1; lag <= 4; lag++) {
        float num = 0.0f;
        for (int i = 0; i < 64 - lag; i++) num += xm[i] * xm[i+lag];
        feat[10 + lag] = num / den;
    }
    // normalize
    for (int i = 0; i < 16; i++) feat[i] = (feat[i] - f_mean[i]) / f_std[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wbuf;
    if (hd[0] != 0x54414546) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 16 || C != 2) { fprintf(stderr, "unexpected feature/class count\n"); return 3; }
    // layout: magic, F, C, reserved, then f_mean[F], f_std[F], W[F*C], b[C] all float32
    const float *ptr = (const float *)(hd + 4);
    const float *f_mean = ptr; ptr += F;
    const float *f_std = ptr; ptr += F;
    const float *W = ptr; ptr += F * C;
    const float *b = ptr;
    // validate size
    long expected = 16 + 4L * (F + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float scores[2];
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat, f_mean, f_std);
        // linear model
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < F; f++) s += feat[f] * W[f * C + c];
            scores[c] = s;
        }
        // argmax
        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```