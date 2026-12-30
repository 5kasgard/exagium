```hypothesis
Family: anofeat-linear (handcrafted anomaly features + logistic regression).
Why: The anomalies (spike, level shift, frequency change) produce distinct signatures in simple temporal statistics (differences, zero-crossings, half-window means). A linear model on 17 such features captures these non-linearities while keeping inference extremely cheap (a few loops + dot product). It should beat label-linear (0.9695) and approach the 0.9815 of anofeat at lower cost. Failure would be if features are insufficiently discriminative (dev accuracy < 0.97) or if float32/float64 mismatch hurts determinism.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 12345
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 200

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = X.astype(np.float32)  # (n, 64)
    mean = f.mean(axis=1)
    std = f.std(axis=1)
    max_val = f.max(axis=1)
    min_val = f.min(axis=1)
    diff1 = f[:, 1:] - f[:, :-1]
    abs_diff1 = np.abs(diff1)
    max_abs_diff1 = abs_diff1.max(axis=1)
    mean_abs_diff1 = abs_diff1.mean(axis=1)
    diff2 = f[:, 2:] - 2*f[:, 1:-1] + f[:, :-2]
    abs_diff2 = np.abs(diff2)
    max_abs_diff2 = abs_diff2.max(axis=1)
    mean_abs_diff2 = abs_diff2.mean(axis=1)
    centered = f - mean[:, None]
    sign_changes = (centered[:, :-1] * centered[:, 1:]) < 0
    zero_crossings = sign_changes.sum(axis=1).astype(np.float32) / 63.0
    half = 32
    mean_first = f[:, :half].mean(axis=1)
    mean_second = f[:, half:].mean(axis=1)
    diff_mean_halves = np.abs(mean_first - mean_second)
    std_first = f[:, :half].std(axis=1)
    std_second = f[:, half:].std(axis=1)
    diff_std_halves = np.abs(std_first - std_second)
    num = (centered[:, :-1] * centered[:, 1:]).sum(axis=1)
    den = (centered**2).sum(axis=1)
    autocorr_lag1 = num / (den + 1e-8)
    energy_high = (diff2**2).sum(axis=1)
    feats = np.column_stack([
        mean, std, max_val, min_val,
        max_abs_diff1, mean_abs_diff1, max_abs_diff2, mean_abs_diff2,
        zero_crossings,
        mean_first, mean_second, diff_mean_halves,
        std_first, std_second, diff_std_halves,
        autocorr_lag1, energy_high
    ]).astype(np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]

    X_recs = records(train_in)
    y_recs = records(train_key)
    n = len(X_recs)
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)

    feats = compute_features(X)
    F = feats.shape[1]

    feat_mean = feats.mean(axis=0).astype(np.float32)
    feat_std = feats.std(axis=0).astype(np.float32)
    feats_norm = (feats - feat_mean) / (feat_std + 1e-8)

    rng = np.random.default_rng(SEED)
    w = rng.normal(0, 0.01, size=F).astype(np.float32)
    b = np.float32(0.0)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = 0.0, 0.0
    t = 0

    for epoch in range(EPOCHS):
        perm = rng.permutation(n)
        for start in range(0, n, BATCH):
            idx = perm[start:start+BATCH]
            Xb = feats_norm[idx]
            yb = y[idx]
            logits = Xb @ w + b
            probs = 1.0 / (1.0 + np.exp(-logits))
            grad = probs - yb
            grad_w = (Xb.T @ grad) / len(idx) + L2 * w
            grad_b = grad.mean()
            t += 1
            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * (grad_w * grad_w)
            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * (grad_b * grad_b)
            m_w_hat = m_w / (1 - beta1**t)
            v_w_hat = v_w / (1 - beta2**t)
            m_b_hat = m_b / (1 - beta1**t)
            v_b_hat = v_b / (1 - beta2**t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + eps)

    magic = 0x414E4F4D
    version = 1
    header = struct.pack("<3I", magic, version, F)
    with open(weights_out, "wb") as f:
        f.write(header)
        f.write(feat_mean.tobytes())
        f.write(feat_std.tobytes())
        f.write(w.tobytes())
        f.write(struct.pack("<f", b))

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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k >> 8) & 255, (k >> 16) & 255, (k >> 24) & 255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

static void compute_features(const unsigned char *x, float *feat) {
    float f[64];
    for (int i = 0; i < 64; i++) f[i] = (float)x[i];

    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += f[i];
    mean /= 64.0f;

    float std = 0.0f;
    float max_val = f[0], min_val = f[0];
    for (int i = 0; i < 64; i++) {
        float d = f[i] - mean;
        std += d * d;
        if (f[i] > max_val) max_val = f[i];
        if (f[i] < min_val) min_val = f[i];
    }
    std = sqrtf(std / 64.0f);

    float max_abs_diff1 = 0.0f, sum_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = fabsf(f[i+1] - f[i]);
        if (d > max_abs_diff1) max_abs_diff1 = d;
        sum_abs_diff1 += d;
    }
    float mean_abs_diff1 = sum_abs_diff1 / 63.0f;

    float max_abs_diff2 = 0.0f, sum_abs_diff2 = 0.0f, energy_high = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = f[i+2] - 2.0f*f[i+1] + f[i];
        float ad = fabsf(d);
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
        sum_abs_diff2 += ad;
        energy_high += d * d;
    }
    float mean_abs_diff2 = sum_abs_diff2 / 62.0f;

    int zero_cross = 0;
    for (int i = 0; i < 63; i++) {
        float c1 = f[i] - mean;
        float c2 = f[i+1] - mean;
        if (c1 * c2 < 0.0f) zero_cross++;
    }
    float zero_crossings = (float)zero_cross / 63.0f;

    float mean_first = 0.0f, mean_second = 0.0f;
    for (int i = 0; i < 32; i++) mean_first += f[i];
    for (int i = 32; i < 64; i++) mean_second += f[i];
    mean_first /= 32.0f;
    mean_second /= 32.0f;
    float diff_mean_halves = fabsf(mean_first - mean_second);

    float std_first = 0.0f, std_second = 0.0f;
    for (int i = 0; i < 32; i++) {
        float d = f[i] - mean_first;
        std_first += d * d;
    }
    for (int i = 32; i < 64; i++) {
        float d = f[i] - mean_second;
        std_second += d * d;
    }
    std_first = sqrtf(std_first / 32.0f);
    std_second = sqrtf(std_second / 32.0f);
    float diff_std_halves = fabsf(std_first - std_second);

    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 64; i++) {
        float c = f[i] - mean;
        den += c * c;
        if (i < 63) num += c * (f[i+1] - mean);
    }
    float autocorr_lag1 = num / (den + 1e-8f);

    feat[0] = mean;
    feat[1] = std;
    feat[2] = max_val;
    feat[3] = min_val;
    feat[4] = max_abs_diff1;
    feat[5] = mean_abs_diff1;
    feat[6] = max_abs_diff2;
    feat[7] = mean_abs_diff2;
    feat[8] = zero_crossings;
    feat[9] = mean_first;
    feat[10] = mean_second;
    feat[11] = diff_mean_halves;
    feat[12] = std_first;
    feat[13] = std_second;
    feat[14] = diff_std_halves;
    feat[15] = autocorr_lag1;
    feat[16] = energy_high;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    long N = atol(argv[3]);
    unsigned char *wbuf = slurp(argv[1], &nw);
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;

    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wbuf;
    uint32_t magic = hdr[0];
    uint32_t version = hdr[1];
    uint32_t F = hdr[2];
    if (magic != 0x414E4F4D || version != 1 || F != 17) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expected = 12 + (3L * F + 1) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *feat_mean = (float *)(wbuf + 12);
    float *feat_std = feat_mean + F;
    float *weights = feat_std + F;
    float bias = weights[F];

    long pos = 0;
    float feat[17];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        float score = bias;
        for (int j = 0; j < F; j++) {
            float normalized = (feat[j] - feat_mean[j]) / (feat_std[j] + 1e-8f);
            score += normalized * weights[j];
        }
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }

    free(wbuf);
    free(xbuf);
    return 0;
}
```