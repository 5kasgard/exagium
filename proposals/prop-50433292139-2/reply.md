```hypothesis
Family: label-sinfeat. The data are 64-sample quantized noisy sinusoids with three anomaly types (spike, level shift, frequency change). Handcrafted features (mean, variance, zero-crossings, autocorrelations, max deviation, differences, skewness) capture the generative structure far better than raw bytes, so a linear classifier on 16 features should exceed label-linear accuracy with drastically lower CPU cost (16×2 weights vs 64×256). Failure would mean the linear model on raw bytes already saturates the task or our features miss critical anomaly signatures.
```

```python
"""label-sinfeat: handcrafted features for anomaly windows + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 16  # number of features
MAGIC = 0x53494E46  # 'SINF'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(arr):  # arr: uint8[64]
    x = arr.astype(np.float64) * (8.0 / 255.0) - 4.0
    mean = x.mean()
    centered = x - mean
    var = np.mean(centered ** 2)
    std = math.sqrt(var) if var > 0 else 1.0
    # zero-crossing rate
    zc = np.sum(centered[:-1] * centered[1:] < 0) / 63.0
    # autocorrelations
    def autocorr(lag):
        if var == 0:
            return 0.0
        return np.mean(centered[:-lag] * centered[lag:]) / var
    ac1 = autocorr(1)
    ac2 = autocorr(2)
    ac4 = autocorr(4)
    max_abs_dev = np.max(np.abs(centered))
    min_val = np.min(x)
    max_val = np.max(x)
    range_val = max_val - min_val
    mean_abs_dev = np.mean(np.abs(centered))
    diff1 = np.abs(x[1:] - x[:-1])
    mean_abs_diff1 = np.mean(diff1)
    diff2 = np.abs(x[2:] - 2 * x[1:-1] + x[:-2])
    mean_abs_diff2 = np.mean(diff2)
    energy_diff1 = np.sum(diff1 ** 2)
    energy_diff2 = np.sum(diff2 ** 2)
    # skewness
    if std > 0:
        skew = np.mean(centered ** 3) / (std ** 3)
    else:
        skew = 0.0
    return np.array([
        mean, std, zc, ac1, ac2, ac4,
        max_abs_dev, min_val, max_val, range_val,
        mean_abs_dev, mean_abs_diff1, mean_abs_diff2,
        energy_diff1, energy_diff2, skew
    ], dtype=np.float64)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # compute features
    Z = np.zeros((n, F), dtype=np.float64)
    for i in range(n):
        Z[i] = compute_features(X_bytes[i])

    # normalize
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std == 0] = 1.0
    Znorm = (Z - f_mean) / f_std

    # logistic regression (linear, H=0)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Znorm[idx].astype(np.float32), y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    out = struct.pack("<3i", MAGIC, F, C)
    out += f_mean.astype(np.float32).tobytes()
    out += f_std.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += b.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sinfeat inference: ./infer weights.bin in.rec N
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

static void compute_features(const unsigned char *bytes, double *feat) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = bytes[i] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0;
    double centered[64];
    double var = 0.0;
    for (int i = 0; i < 64; i++) {
        centered[i] = x[i] - mean;
        var += centered[i] * centered[i];
    }
    var /= 64.0;
    double std = var > 0.0 ? sqrt(var) : 1.0;

    // zero-crossing rate
    int zc = 0;
    for (int i = 0; i < 63; i++) if (centered[i] * centered[i+1] < 0.0) zc++;
    feat[2] = zc / 63.0;

    // autocorrelations
    auto ac = [&](int lag) -> double {
        if (var == 0.0) return 0.0;
        double sum = 0.0;
        for (int i = 0; i < 64 - lag; i++) sum += centered[i] * centered[i+lag];
        return sum / (64.0 - lag) / var;
    };
    feat[3] = ac(1);
    feat[4] = ac(2);
    feat[5] = ac(4);

    double max_abs_dev = 0.0, min_val = x[0], max_val = x[0];
    double mean_abs_dev = 0.0;
    for (int i = 0; i < 64; i++) {
        double ad = fabs(centered[i]);
        if (ad > max_abs_dev) max_abs_dev = ad;
        if (x[i] < min_val) min_val = x[i];
        if (x[i] > max_val) max_val = x[i];
        mean_abs_dev += ad;
    }
    mean_abs_dev /= 64.0;
    feat[6] = max_abs_dev;
    feat[7] = min_val;
    feat[8] = max_val;
    feat[9] = max_val - min_val;
    feat[10] = mean_abs_dev;

    // differences
    double mad1 = 0.0, mad2 = 0.0, ed1 = 0.0, ed2 = 0.0;
    for (int i = 0; i < 63; i++) {
        double d = fabs(x[i+1] - x[i]);
        mad1 += d;
        ed1 += d * d;
    }
    mad1 /= 63.0;
    feat[11] = mad1;
    feat[13] = ed1;

    for (int i = 0; i < 62; i++) {
        double d = fabs(x[i+2] - 2.0*x[i+1] + x[i]);
        mad2 += d;
        ed2 += d * d;
    }
    mad2 /= 62.0;
    feat[12] = mad2;
    feat[14] = ed2;

    // skewness
    double skew = 0.0;
    if (std > 0.0) {
        double m3 = 0.0;
        for (int i = 0; i < 64; i++) m3 += centered[i] * centered[i] * centered[i];
        skew = (m3 / 64.0) / (std * std * std);
    }
    feat[15] = skew;

    feat[0] = mean;
    feat[1] = std;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x53494E46) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 16 || C != 2) { fprintf(stderr, "bad F or C\n"); return 3; }
    long expected = 12 + 4L * (2 * F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std = f_mean + F;
    const float *W = f_std + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat[16];
    float norm_feat[16];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < F; j++) {
            norm_feat[j] = (float)((feat[j] - f_mean[j]) / f_std[j]);
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < F; j++) sum += norm_feat[j] * W[(long)j * C + c];
            scores[c] = sum;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```