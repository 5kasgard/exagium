```hypothesis
Family: label-featlin (feature-based linear). Compute 12 handcrafted statistical features per 64‑byte window (mean, std, min, max, mean/max abs first difference, mean abs second difference, autocorrelation at lags 1&2, sum of squared differences, sign‑change count, mean abs value) and train a logistic regression. This captures temporal anomalies (spikes, level shifts, frequency changes) that per‑byte linear models miss, while inference stays ultra‑fast (12 features → 2 classes). Failure: dev accuracy does not beat label-linear by ≥0.5%.
```

```python
"""label-featlin: feature-based linear classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Extracts 12 handcrafted features from each 64-byte window, trains a
logistic regression with Adam (lr=3e-3, L2=1e-4, batch=64, epochs≤100).
Exports: magic 0x46454C31, n_feat, n_class; float32 W[n_feat][n_class], b[n_class]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454C31  # "FEL1"
N_FEAT = 12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(x):  # x: uint8 array length 64
    xf = x.astype(np.float32)
    f = np.zeros(N_FEAT, dtype=np.float32)
    f[0] = xf.mean()
    f[1] = xf.std()
    f[2] = xf.min()
    f[3] = xf.max()
    diff = xf[1:] - xf[:-1]                 # 63
    f[4] = np.abs(diff).mean()
    f[5] = np.abs(diff).max()
    diff2 = diff[1:] - diff[:-1]            # 62
    f[6] = np.abs(diff2).mean()
    xm = xf - f[0]
    var = np.sum(xm * xm)
    if var > 0:
        f[7] = np.sum(xm[:-1] * xm[1:]) / var
        f[8] = np.sum(xm[:-2] * xm[2:]) / var
    else:
        f[7] = f[8] = 0.0
    f[9] = np.sum(diff * diff)
    f[10] = np.sum((diff[:-1] * diff[1:]) < 0)
    f[11] = np.abs(xf).mean()
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Feature matrix
    Z = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        Z[i] = extract_features(X_bytes[i])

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
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlin inference: ./infer weights.bin in.rec N
 * Computes 12 features from 64-byte window, applies linear classifier. */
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

/* Extract 12 features from 64 uint8 samples into float[12]. */
static void extract_features(const unsigned char *x, float *f) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    float sum = 0.0f, sum2 = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = xf[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    float std = var > 0 ? sqrtf(var) : 0.0f;
    f[0] = mean;
    f[1] = std;
    f[2] = minv;
    f[3] = maxv;

    float diff[63];
    float abs_diff_sum = 0.0f, abs_diff_max = 0.0f;
    for (int i = 0; i < 63; i++) {
        diff[i] = xf[i+1] - xf[i];
        float ad = fabsf(diff[i]);
        abs_diff_sum += ad;
        if (ad > abs_diff_max) abs_diff_max = ad;
    }
    f[4] = abs_diff_sum / 63.0f;
    f[5] = abs_diff_max;

    float diff2[62], abs_diff2_sum = 0.0f;
    for (int i = 0; i < 62; i++) {
        diff2[i] = diff[i+1] - diff[i];
        abs_diff2_sum += fabsf(diff2[i]);
    }
    f[6] = abs_diff2_sum / 62.0f;

    float xm[64];
    for (int i = 0; i < 64; i++) xm[i] = xf[i] - mean;
    float var_sum = 0.0f;
    for (int i = 0; i < 64; i++) var_sum += xm[i] * xm[i];

    if (var_sum > 0) {
        float ac1 = 0.0f, ac2 = 0.0f;
        for (int i = 0; i < 63; i++) ac1 += xm[i] * xm[i+1];
        for (int i = 0; i < 62; i++) ac2 += xm[i] * xm[i+2];
        f[7] = ac1 / var_sum;
        f[8] = ac2 / var_sum;
    } else {
        f[7] = f[8] = 0.0f;
    }

    float sq_diff_sum = 0.0f;
    for (int i = 0; i < 63; i++) sq_diff_sum += diff[i] * diff[i];
    f[9] = sq_diff_sum;

    int sign_changes = 0;
    for (int i = 0; i < 62; i++) {
        if (diff[i] * diff[i+1] < 0) sign_changes++;
    }
    f[10] = (float)sign_changes;

    float abs_sum = 0.0f;
    for (int i = 0; i < 64; i++) abs_sum += fabsf(xf[i]);
    f[11] = abs_sum / 64.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 12 || C != 2) { fprintf(stderr, "unexpected model dims\n"); return 3; }
    long expected = 12 + 4L * (n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 3);
    const float *b = W + n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat);
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < n_feat; f++) s += feat[f] * W[f * C + c];
            score[c] = s;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```