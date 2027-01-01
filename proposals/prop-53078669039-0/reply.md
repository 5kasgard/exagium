```hypothesis
The three anomaly types (spike, level shift, frequency change) each leave distinct statistical fingerprints on a 64-sample window. A tiny set of handcrafted features (mean, std, min, max, median, MAD, max-deviation, zero-crossings, diff-std, max-diff) captures these fingerprints. A logistic regression on these 10 features should surpass per-byte linear models (0.9695) and approach the 0.9880 frontier at a fraction of the inference cost (only 10 features vs 64*256 lookups).
```

```python
"""featlog2: logistic regression on 10 handcrafted features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # "FEAT" little-endian
D = 10  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8 -> (n, D) float64
    n = X.shape[0]
    f = np.zeros((n, D), dtype=np.float64)
    x = X.astype(np.float64)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: min
    f[:, 2] = x.min(axis=1)
    # 3: max
    f[:, 3] = x.max(axis=1)
    # 4: median
    f[:, 4] = np.median(x, axis=1)
    # 5: MAD (median absolute deviation from median)
    med = f[:, 4:5]
    f[:, 5] = np.median(np.abs(x - med), axis=1)
    # 6: max absolute deviation from median
    f[:, 6] = np.max(np.abs(x - med), axis=1)
    # 7: zero-crossings of (x - mean)
    xc = x - f[:, 0:1]
    signs = np.sign(xc)
    signs[signs == 0] = 1  # treat zero as positive
    f[:, 7] = np.sum(signs[:, 1:] != signs[:, :-1], axis=1)
    # 8: std of first differences
    diff = x[:, 1:] - x[:, :-1]
    f[:, 8] = diff.std(axis=1)
    # 9: max absolute first difference
    f[:, 9] = np.max(np.abs(diff), axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    F = extract_features(X)  # (n, D)
    n, d = F.shape
    assert d == D

    rng = np.random.default_rng(SEED)
    # feature normalization (on training set)
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0) + 1e-8
    Zn = (F - f_mean) / f_std  # (n, D)

    # logistic regression weights: W (D, C), b (C)
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zn[idx].astype(np.float32), y[idx]
            # softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, D, f_mean[D], f_std[D], W[D*C], b[C] (all float32 little-endian)
    out = struct.pack("<2i", MAGIC, D)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* featlog2 infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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

/* median of 64 floats */
static float median64(float *a) {
    float tmp[64];
    memcpy(tmp, a, 64 * sizeof(float));
    for (int i = 0; i < 63; i++)
        for (int j = i + 1; j < 64; j++)
            if (tmp[j] < tmp[i]) { float t = tmp[i]; tmp[i] = tmp[j]; tmp[j] = t; }
    return 0.5f * (tmp[31] + tmp[32]);
}

/* median absolute deviation from median */
static float mad64(float *a, float med) {
    float dev[64];
    for (int i = 0; i < 64; i++) dev[i] = fabsf(a[i] - med);
    return median64(dev);
}

static void extract_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += xf[i];
    float mean = sum / 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = xf[i] - mean; var += d * d; }
    float std = sqrtf(var / 64.0f);

    float mn = xf[0], mx = xf[0];
    for (int i = 1; i < 64; i++) {
        if (xf[i] < mn) mn = xf[i];
        if (xf[i] > mx) mx = xf[i];
    }

    float med = median64(xf);
    float mad = mad64(xf, med);

    float max_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = fabsf(xf[i] - med);
        if (d > max_dev) max_dev = d;
    }

    int zc = 0;
    float prev = xf[0] - mean;
    for (int i = 1; i < 64; i++) {
        float cur = xf[i] - mean;
        if ((prev > 0 && cur < 0) || (prev < 0 && cur > 0)) zc++;
        prev = cur;
    }

    float diff_sum = 0.0f, diff_sq = 0.0f;
    float max_diff = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = xf[i] - xf[i-1];
        diff_sum += d;
        diff_sq += d * d;
        float ad = fabsf(d);
        if (ad > max_diff) max_diff = ad;
    }
    float diff_mean = diff_sum / 63.0f;
    float diff_var = diff_sq / 63.0f - diff_mean * diff_mean;
    if (diff_var < 0) diff_var = 0;
    float diff_std = sqrtf(diff_var);

    feat[0] = mean;
    feat[1] = std;
    feat[2] = mn;
    feat[3] = mx;
    feat[4] = med;
    feat[5] = mad;
    feat[6] = max_dev;
    feat[7] = (float)zc;
    feat[8] = diff_std;
    feat[9] = max_diff;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x46454154) { fprintf(stderr, "bad magic\n"); return 3; }
    int D = hdr[1];
    if (D != 10) { fprintf(stderr, "unexpected D=%d\n", D); return 3; }
    long expected = 8 + 4L * D * 3 + 4L * D * 2 + 4L * 2; /* magic,D, mean,std, W, b */
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *f_mean = (float *)(hdr + 2);
    float *f_std  = f_mean + D;
    float *W      = f_std + D;      /* D x 2 */
    float *b      = W + D * 2;      /* 2 */

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], zn[10], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat);
        for (int j = 0; j < D; j++) zn[j] = (feat[j] - f_mean[j]) / f_std[j];
        for (int c = 0; c < 2; c++) {
            float s = b[c];
            for (int j = 0; j < D; j++) s += zn[j] * W[j * 2 + c];
            score[c] = s;
        }
        unsigned char best = score[1] > score[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```