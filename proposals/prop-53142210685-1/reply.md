```hypothesis
Family: label-feat-linear (linear model on 16 handcrafted features). The anomalies (spike, level shift, frequency change) create distinct statistical signatures in the 64-sample window (mean shift, variance change, difference outliers, autocorrelation drop, zero-crossing changes). A linear model on these 16 features should capture the signal with far fewer parameters than raw-byte linear, reducing overfitting on the 10% positive class and lowering inference cost. If dev accuracy does not exceed label-linear, or if feature-extraction overhead makes inference slower, the hypothesis fails.
```
```python
"""label-feat-linear: linear model on 16 handcrafted features from 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x46454154, int32 F=16, int32 C=2,
float32 mean[F], float32 std[F], float32 W[F*C], float32 b[C] (row-major W)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, C = 16, 2
MAGIC = 0x46454154  # "FEAT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8 -> (n, 16) float32
    n = X.shape[0]
    x = X.astype(np.float32)
    feat = np.zeros((n, F), dtype=np.float32)
    # 0: mean, 1: std, 2: min, 3: max
    feat[:, 0] = x.mean(axis=1)
    feat[:, 1] = x.std(axis=1)
    feat[:, 2] = x.min(axis=1)
    feat[:, 3] = x.max(axis=1)
    # first differences (63)
    d1 = x[:, 1:] - x[:, :-1]
    ad1 = np.abs(d1)
    feat[:, 4] = ad1.mean(axis=1)          # mean abs diff1
    feat[:, 5] = d1.std(axis=1)            # std diff1
    feat[:, 6] = d1.max(axis=1)            # max diff1
    feat[:, 7] = d1.min(axis=1)            # min diff1
    # second differences (62)
    d2 = d1[:, 1:] - d1[:, :-1]
    feat[:, 8] = np.abs(d2).mean(axis=1)   # mean abs diff2
    # 9: count >200, 10: count <50
    feat[:, 9] = (x > 200).sum(axis=1)
    feat[:, 10] = (x < 50).sum(axis=1)
    # 11: mean first half, 12: mean second half
    feat[:, 11] = x[:, :32].mean(axis=1)
    feat[:, 12] = x[:, 32:].mean(axis=1)
    # 13: autocorr lag1, 14: autocorr lag2
    xc = x - x.mean(axis=1, keepdims=True)
    denom = (xc * xc).sum(axis=1) + 1e-8
    feat[:, 13] = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / denom
    feat[:, 14] = (xc[:, :-2] * xc[:, 2:]).sum(axis=1) / denom
    # 15: zero-crossing rate of d1
    signs = np.sign(d1)
    zc = ((signs[:, :-1] * signs[:, 1:]) < 0).sum(axis=1)
    feat[:, 15] = zc / 62.0
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Z = extract_features(X)
    # normalize features
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    n, k = Z.shape
    assert k == F
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), np.float32)
    b = np.zeros(C, np.float32)
    state = [(np.zeros_like(W), np.zeros_like(W)), (np.zeros_like(b), np.zeros_like(b))]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip([W, b], [gW, gb])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # pack weights
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-feat-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1).
 * Weights format: magic 0x46454154, int32 F=16, int32 C=2,
 * float32 mean[F], float32 std[F], float32 W[F*C] (row-major), float32 b[C]. */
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

static void compute_features(const unsigned char *x, float *feat, const float *mean, const float *std) {
    float sum = 0.0f, sum2 = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean_x = sum / 64.0f;
    float std_x = sqrtf(sum2 / 64.0f - mean_x * mean_x);
    feat[0] = mean_x; feat[1] = std_x; feat[2] = minv; feat[3] = maxv;

    float d1[63], ad1_sum = 0.0f, d1_sum2 = 0.0f, d1_max = -1e9f, d1_min = 1e9f;
    for (int i = 0; i < 63; i++) {
        float d = (float)x[i+1] - (float)x[i];
        d1[i] = d;
        float ad = fabsf(d);
        ad1_sum += ad;
        d1_sum2 += d * d;
        if (d > d1_max) d1_max = d;
        if (d < d1_min) d1_min = d;
    }
    float mean_d1 = ad1_sum / 63.0f;
    float std_d1 = sqrtf(d1_sum2 / 63.0f - (ad1_sum/63.0f)*(ad1_sum/63.0f)); // actually mean of d1 is not ad1_sum/63, but we need mean of d1 for std
    // Recompute mean of d1 (not absolute) for std
    float mean_d1_raw = 0.0f;
    for (int i = 0; i < 63; i++) mean_d1_raw += d1[i];
    mean_d1_raw /= 63.0f;
    std_d1 = sqrtf(d1_sum2 / 63.0f - mean_d1_raw * mean_d1_raw);
    feat[4] = mean_d1; feat[5] = std_d1; feat[6] = d1_max; feat[7] = d1_min;

    float d2_sum_abs = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d2 = d1[i+1] - d1[i];
        d2_sum_abs += fabsf(d2);
    }
    feat[8] = d2_sum_abs / 62.0f;

    int cnt_hi = 0, cnt_lo = 0;
    for (int i = 0; i < 64; i++) {
        if (x[i] > 200) cnt_hi++;
        if (x[i] < 50) cnt_lo++;
    }
    feat[9] = (float)cnt_hi;
    feat[10] = (float)cnt_lo;

    float sum_first = 0.0f, sum_last = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += (float)x[i];
    for (int i = 32; i < 64; i++) sum_last += (float)x[i];
    feat[11] = sum_first / 32.0f;
    feat[12] = sum_last / 32.0f;

    // autocorrelation lag 1 and 2
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = (float)x[i] - mean_x;
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) denom += xc[i] * xc[i];
    denom += 1e-8f;
    float ac1 = 0.0f, ac2 = 0.0f;
    for (int i = 0; i < 63; i++) ac1 += xc[i] * xc[i+1];
    for (int i = 0; i < 62; i++) ac2 += xc[i] * xc[i+2];
    feat[13] = ac1 / denom;
    feat[14] = ac2 / denom;

    // zero-crossing rate of d1
    int zc = 0;
    for (int i = 0; i < 62; i++) {
        if (d1[i] == 0.0f) continue;
        if (d1[i+1] == 0.0f) continue;
        if ((d1[i] > 0.0f) != (d1[i+1] > 0.0f)) zc++;
    }
    feat[15] = (float)zc / 62.0f;

    // normalize
    for (int i = 0; i < 16; i++) {
        feat[i] = (feat[i] - mean[i]) / std[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x46454154 || hdr[1] != 16 || hdr[2] != 2) { fprintf(stderr, "bad weights header\n"); return 3; }
    int F = 16, C = 2;
    size_t expected = 12 + 4L*F*2 + 4L*F*C + 4L*C; // mean, std, W, b
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    const float *mean = (const float *)(hdr + 3);
    const float *std = mean + F;
    const float *W = std + F;
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat, mean, std);
        logits[0] = b[0]; logits[1] = b[1];
        for (int f = 0; f < F; f++) {
            float w0 = W[f * C + 0];
            float w1 = W[f * C + 1];
            logits[0] += feat[f] * w0;
            logits[1] += feat[f] * w1;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```