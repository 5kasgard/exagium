```hypothesis
The anomaly windows are 64-sample noisy sinusoids with rare injected spikes, level shifts, or frequency changes. A linear model on raw samples (label-linear) must learn weights for each time step, but anomalies are local patterns that are better captured by a few hand-crafted statistics. We propose a logistic regression on 8 statistics (mean, std, range, max first/second difference, zero crossings, lag-1 autocorrelation, peak position) computed per window. These features directly measure the disruptions caused by anomalies. With only 8 features, inference is cheaper than 64-feature linear models while preserving accuracy. If the statistics are insufficient to separate the classes, dev accuracy will not exceed label-linear.
```

```python
"""label-stat: logistic regression on 8 hand-crafted statistics of 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x53544154, n_feat (int32), n_class (int32),
float32 feat_mean[n_feat], feat_std[n_feat], weight[n_feat][n_class], bias[n_class]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"
N_FEAT = 8
N_CLASS = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8 -> (n, 8) float32
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)  # 0..255
    # 1: mean
    f[:, 0] = x.mean(axis=1)
    # 2: std
    f[:, 1] = x.std(axis=1)
    # 3: range
    f[:, 2] = x.max(axis=1) - x.min(axis=1)
    # 4: max absolute first difference
    diff1 = np.abs(x[:, 1:] - x[:, :-1])
    f[:, 3] = diff1.max(axis=1)
    # 5: max absolute second difference
    diff2 = np.abs(x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2])
    f[:, 4] = diff2.max(axis=1)
    # 6: zero crossings (using mean as reference)
    xc = x - f[:, 0:1]
    signs = np.sign(xc)
    zero_cross = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1)
    f[:, 5] = zero_cross.astype(np.float32)
    # 7: lag-1 autocorrelation (Pearson)
    x1 = x[:, :-1]
    x2 = x[:, 1:]
    x1m = x1.mean(axis=1, keepdims=True)
    x2m = x2.mean(axis=1, keepdims=True)
    num = ((x1 - x1m) * (x2 - x2m)).sum(axis=1)
    den = np.sqrt(((x1 - x1m) ** 2).sum(axis=1) * ((x2 - x2m) ** 2).sum(axis=1))
    f[:, 6] = np.where(den > 0, num / den, 0.0)
    # 8: position of max absolute deviation from mean (normalized 0..1)
    dev = np.abs(xc)
    pos = dev.argmax(axis=1).astype(np.float32) / 63.0
    f[:, 7] = pos
    return f


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Feature extraction
    F = compute_features(X)  # (n, 8) float32
    # Normalize features using training statistics
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = (F - feat_mean) / feat_std  # (n, 8)

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, N_CLASS)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(N_CLASS, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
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

    # Write weights
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASS)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-stat inference: ./infer weights.bin in.rec N
 * Computes 8 statistics per 64-byte window, normalizes, linear classification. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x53544154) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = (int)hdr[1], n_class = (int)hdr[2];
    if (n_feat != 8 || n_class != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 12 + (size_t)n_feat * 4 * 2 + (size_t)n_feat * n_class * 4 + (size_t)n_class * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hdr + 3);
    const float *feat_std = feat_mean + n_feat;
    const float *W = feat_std + n_feat;
    const float *b = W + (size_t)n_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 1: mean
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;
        // 2: std
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d * d; }
        float std = sqrtf(var / 64.0f);
        // 3: range
        float minv = xf[0], maxv = xf[0];
        for (int j = 1; j < 64; j++) { if (xf[j] < minv) minv = xf[j]; if (xf[j] > maxv) maxv = xf[j]; }
        float range = maxv - minv;
        // 4: max abs first diff
        float max_diff1 = 0.0f;
        for (int j = 1; j < 64; j++) { float d = fabsf(xf[j] - xf[j-1]); if (d > max_diff1) max_diff1 = d; }
        // 5: max abs second diff
        float max_diff2 = 0.0f;
        for (int j = 2; j < 64; j++) { float d = fabsf(xf[j] - 2*xf[j-1] + xf[j-2]); if (d > max_diff2) max_diff2 = d; }
        // 6: zero crossings (using mean)
        int zero_cross = 0;
        float prev = xf[0] - mean;
        for (int j = 1; j < 64; j++) {
            float cur = xf[j] - mean;
            if (prev * cur < 0) zero_cross++;
            prev = cur;
        }
        // 7: lag-1 autocorrelation
        float x1m = 0.0f, x2m = 0.0f;
        for (int j = 0; j < 63; j++) { x1m += xf[j]; x2m += xf[j+1]; }
        x1m /= 63.0f; x2m /= 63.0f;
        float num = 0.0f, den1 = 0.0f, den2 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d1 = xf[j] - x1m;
            float d2 = xf[j+1] - x2m;
            num += d1 * d2;
            den1 += d1 * d1;
            den2 += d2 * d2;
        }
        float acf = (den1 > 0 && den2 > 0) ? num / sqrtf(den1 * den2) : 0.0f;
        // 8: position of max abs deviation
        float max_dev = -1.0f; int max_pos = 0;
        for (int j = 0; j < 64; j++) {
            float d = fabsf(xf[j] - mean);
            if (d > max_dev) { max_dev = d; max_pos = j; }
        }
        float pos_norm = max_pos / 63.0f;

        // Assemble features
        feat[0] = mean; feat[1] = std; feat[2] = range; feat[3] = max_diff1;
        feat[4] = max_diff2; feat[5] = (float)zero_cross; feat[6] = acf; feat[7] = pos_norm;

        // Normalize
        for (int f = 0; f < 8; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // Linear classification
        for (int c = 0; c < 2; c++) {
            float s = b[c];
            for (int f = 0; f < 8; f++) s += feat[f] * W[(size_t)f * 2 + c];
            score[c] = s;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```