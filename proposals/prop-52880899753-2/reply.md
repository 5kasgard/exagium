```hypothesis
Family: label-difeat (difference features + logistic regression). The 64-byte windows are quantized sinusoids; anomalies are temporal (spike, level shift, frequency change). Hand-crafted difference/statistical features (16 dims) capture these directly, so a linear model on features should beat per-byte linear (label-linear) at far lower cost (16×2 weights vs 64×256 tables). Failure: if features miss the anomaly signatures or quantization destroys signal, accuracy stays ≤ label-linear.
```
```python
"""label-difeat: temporal difference features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x44494654 ("FEAT" LE), int32 n_features, int32 C, float32 W[n_features*C], float32 b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 16
MAGIC = 0x44494654  # "FEAT" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(x):  # x: uint8[64] -> float32[16]
    x = x.astype(np.float32)
    x = (x - 127.5) / 127.5  # normalize to ~[-1, 1]
    f = np.zeros(N_FEAT, np.float32)
    f[0] = x.mean()
    f[1] = x.std()
    d1 = np.diff(x)                 # 63
    f[2] = np.abs(d1).max()
    f[3] = np.abs(d1).mean()
    d2 = np.diff(d1)                # 62
    f[4] = np.abs(d2).max()
    f[5] = np.abs(d2).mean()
    half = 32
    f[6] = x[:half].mean() - x[half:].mean()
    sx = x.std()
    if sx > 1e-6:
        f[7] = np.corrcoef(x[:-1], x[1:])[0, 1]
    else:
        f[7] = 0.0
    f[8] = x.min()
    f[9] = x.max()
    f[10] = f[9] - f[8]
    f[11] = ((d1[:-1] * d1[1:]) < 0).sum() / 62.0
    f[12] = (d2 * d2).sum() / 62.0
    m3 = ((d1 - d1.mean())**3).mean()
    s3 = d1.std()
    f[13] = m3 / (s3**3 + 1e-8) if s3 > 1e-6 else 0.0
    m4 = ((d1 - d1.mean())**4).mean()
    s4 = d1.std()
    f[14] = m4 / (s4**4 + 1e-8) - 3.0 if s4 > 1e-6 else 0.0
    f[15] = f[2] / (f[3] + 1e-8)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_raw.shape[0]

    # Compute features for all samples
    X = np.zeros((n, N_FEAT), np.float32)
    for i in range(n):
        X[i] = compute_features(X_raw[i])

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits, dtype=np.float32)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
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

    # Write weights
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-difeat infer: ./infer weights.bin in.rec N
 * Computes 16 temporal features per 64-byte record, applies linear weights, outputs argmax class. */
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

#define N_FEAT 16
#define D 64

static void compute_features(const unsigned char *x, float *f) {
    float xf[D];
    for (int i = 0; i < D; i++) xf[i] = (x[i] - 127.5f) / 127.5f;

    float sum = 0.0f, sum2 = 0.0f;
    float xmin = xf[0], xmax = xf[0];
    for (int i = 0; i < D; i++) {
        sum += xf[i];
        sum2 += xf[i] * xf[i];
        if (xf[i] < xmin) xmin = xf[i];
        if (xf[i] > xmax) xmax = xf[i];
    }
    float mean = sum / D;
    float var = sum2 / D - mean * mean;
    float std = var > 0 ? sqrtf(var) : 0.0f;
    f[0] = mean;
    f[1] = std;

    float d1[D-1];
    float max_abs_d1 = 0.0f, sum_abs_d1 = 0.0f;
    for (int i = 0; i < D-1; i++) {
        d1[i] = xf[i+1] - xf[i];
        float ad = fabsf(d1[i]);
        if (ad > max_abs_d1) max_abs_d1 = ad;
        sum_abs_d1 += ad;
    }
    f[2] = max_abs_d1;
    f[3] = sum_abs_d1 / (D-1);

    float d2[D-2];
    float max_abs_d2 = 0.0f, sum_abs_d2 = 0.0f, sum_d2_sq = 0.0f;
    for (int i = 0; i < D-2; i++) {
        d2[i] = d1[i+1] - d1[i];
        float ad = fabsf(d2[i]);
        if (ad > max_abs_d2) max_abs_d2 = ad;
        sum_abs_d2 += ad;
        sum_d2_sq += d2[i] * d2[i];
    }
    f[4] = max_abs_d2;
    f[5] = sum_abs_d2 / (D-2);

    float sum_first = 0.0f, sum_second = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += xf[i];
    for (int i = 32; i < D; i++) sum_second += xf[i];
    f[6] = sum_first / 32.0f - sum_second / 32.0f;

    float corr_num = 0.0f, corr_den1 = 0.0f, corr_den2 = 0.0f;
    for (int i = 0; i < D-1; i++) {
        float dx1 = xf[i] - mean;
        float dx2 = xf[i+1] - mean;
        corr_num += dx1 * dx2;
        corr_den1 += dx1 * dx1;
        corr_den2 += dx2 * dx2;
    }
    f[7] = (corr_den1 > 1e-6f && corr_den2 > 1e-6f) ? corr_num / sqrtf(corr_den1 * corr_den2) : 0.0f;

    f[8] = xmin;
    f[9] = xmax;
    f[10] = xmax - xmin;

    int zc = 0;
    for (int i = 0; i < D-2; i++) {
        if (d1[i] * d1[i+1] < 0.0f) zc++;
    }
    f[11] = zc / 62.0f;

    f[12] = sum_d2_sq / (D-2);

    float d1_mean = sum_abs_d1 / (D-1);
    float m3 = 0.0f, m4 = 0.0f, var_d1 = 0.0f;
    for (int i = 0; i < D-1; i++) {
        float diff = d1[i] - d1_mean;
        float diff2 = diff * diff;
        var_d1 += diff2;
        m3 += diff * diff2;
        m4 += diff2 * diff2;
    }
    var_d1 /= (D-1);
    float std_d1 = var_d1 > 0 ? sqrtf(var_d1) : 0.0f;
    m3 /= (D-1);
    m4 /= (D-1);
    f[13] = std_d1 > 1e-6f ? m3 / (std_d1 * std_d1 * std_d1) : 0.0f;
    f[14] = std_d1 > 1e-6f ? m4 / (var_d1 * var_d1) - 3.0f : 0.0f;
    f[15] = max_abs_d1 / (f[3] + 1e-8f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != N_FEAT || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L * n_feat * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 3);
    const float *b = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[N_FEAT], scores[256];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        compute_features(xi, feat);
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < n_feat; j++) {
            float fj = feat[j];
            for (int c = 0; c < C; c++) scores[c] += fj * W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```