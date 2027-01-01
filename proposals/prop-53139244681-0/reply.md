```hypothesis
Family: specfeat — spectral/temporal feature extractor + small MLP.
Why: The data are quantized noisy sinusoids; anomalies (spikes, level shifts, frequency changes) have distinct signatures in DCT spectrum, autocorrelation, and difference statistics. Handcrafted features capture these efficiently, and a tiny MLP on top beats raw-byte linear models.
Failure signal: dev accuracy ≤ 0.9695 (label-linear) or >60k instructions/item.
```
```python
"""specfeat: anomaly detection via DCT/stat features + 1-hidden-layer MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53464D4C  # 'SFML'
NFEAT = 33  # fixed by extract_features


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(x):  # x: (64,) uint8 -> (33,) float32
    x_f = x.astype(np.float64)
    n = x_f.shape[0]
    feats = []

    mean = x_f.mean()
    std = x_f.std(ddof=0)
    feats.append(mean)
    feats.append(std)
    feats.append(x_f.min())
    feats.append(x_f.max())
    feats.append(x_f.max() - x_f.min())

    if std > 0:
        z = (x_f - mean) / std
        feats.append((z**3).mean())
        feats.append((z**4).mean() - 3.0)
    else:
        feats.append(0.0)
        feats.append(0.0)

    x_dm = x_f - mean
    zc = ((x_dm[:-1] * x_dm[1:]) < 0).sum()
    feats.append(zc / (n - 1))

    for lag in (1, 2, 4, 8, 16):
        if lag < n:
            c = np.corrcoef(x_f[:-lag], x_f[lag:])[0, 1]
            feats.append(0.0 if np.isnan(c) else c)
        else:
            feats.append(0.0)

    diff1 = np.diff(x_f)
    feats.append(diff1.mean())
    feats.append(diff1.std(ddof=0))
    feats.append(np.abs(diff1).max())

    diff2 = np.diff(diff1)
    feats.append(np.abs(diff2).max())

    # DCT-II first 16 coefficients (orthonormal)
    N = n
    for k in range(16):
        s = 0.0
        for nn in range(N):
            s += x_f[nn] * math.cos(math.pi * k * (nn + 0.5) / N)
        if k == 0:
            s *= 1.0 / math.sqrt(N)
        else:
            s *= math.sqrt(2.0 / N)
        feats.append(s)

    return np.array(feats, dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_raw.shape[0]

    # Feature matrix
    Z = np.stack([extract_features(X_raw[i]) for i in range(n)], axis=0).astype(np.float32)

    # Feature normalization (population stats on train)
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0, ddof=0)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std

    rng = np.random.default_rng(SEED)
    k = NFEAT
    # He init
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0, dtype=np.float32)
            logits = h @ W2 + b2
            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, F, H, C; f_mean[F], f_std[F]; W1[F,H], b1[H], W2[H,C], b2[C]
    out = struct.pack("<4i", MAGIC, NFEAT, H, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* specfeat inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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

/* Compute 33 features from 64-byte window (matches Python extract_features). */
static void compute_features(const unsigned char *x, float *feat, const float *f_mean, const float *f_std) {
    double x_f[64];
    for (int i = 0; i < 64; i++) x_f[i] = (double)x[i];

    double mean = 0.0;
    for (int i = 0; i < 64; i++) mean += x_f[i];
    mean /= 64.0;

    double var = 0.0;
    for (int i = 0; i < 64; i++) { double d = x_f[i] - mean; var += d * d; }
    double std = sqrt(var / 64.0);

    double minv = x_f[0], maxv = x_f[0];
    for (int i = 1; i < 64; i++) { if (x_f[i] < minv) minv = x_f[i]; if (x_f[i] > maxv) maxv = x_f[i]; }

    feat[0] = (float)mean;
    feat[1] = (float)std;
    feat[2] = (float)minv;
    feat[3] = (float)maxv;
    feat[4] = (float)(maxv - minv);

    if (std > 0.0) {
        double skew = 0.0, kurt = 0.0;
        for (int i = 0; i < 64; i++) {
            double z = (x_f[i] - mean) / std;
            double z2 = z * z;
            skew += z * z2;
            kurt += z2 * z2;
        }
        feat[5] = (float)(skew / 64.0);
        feat[6] = (float)(kurt / 64.0 - 3.0);
    } else {
        feat[5] = 0.0f; feat[6] = 0.0f;
    }

    int zc = 0;
    for (int i = 0; i < 63; i++) {
        double a = x_f[i] - mean, b = x_f[i+1] - mean;
        if (a * b < 0.0) zc++;
    }
    feat[7] = (float)zc / 63.0f;

    int lag_idx = 8;
    int lags[5] = {1, 2, 4, 8, 16};
    for (int li = 0; li < 5; li++) {
        int lag = lags[li];
        if (lag < 64) {
            double cov = 0.0, var1 = 0.0, var2 = 0.0;
            for (int i = 0; i < 64 - lag; i++) {
                double d1 = x_f[i] - mean;
                double d2 = x_f[i+lag] - mean;
                cov += d1 * d2;
                var1 += d1 * d1;
                var2 += d2 * d2;
            }
            double denom = sqrt(var1 * var2);
            feat[lag_idx++] = (denom > 0.0) ? (float)(cov / denom) : 0.0f;
        } else {
            feat[lag_idx++] = 0.0f;
        }
    }

    double diff1[63];
    for (int i = 0; i < 63; i++) diff1[i] = x_f[i+1] - x_f[i];
    double d1_mean = 0.0, d1_var = 0.0, d1_maxabs = 0.0;
    for (int i = 0; i < 63; i++) {
        d1_mean += diff1[i];
        double ad = fabs(diff1[i]); if (ad > d1_maxabs) d1_maxabs = ad;
    }
    d1_mean /= 63.0;
    for (int i = 0; i < 63; i++) { double d = diff1[i] - d1_mean; d1_var += d * d; }
    feat[13] = (float)d1_mean;
    feat[14] = (float)sqrt(d1_var / 63.0);
    feat[15] = (float)d1_maxabs;

    double diff2[62], d2_maxabs = 0.0;
    for (int i = 0; i < 62; i++) {
        diff2[i] = diff1[i+1] - diff1[i];
        double ad = fabs(diff2[i]); if (ad > d2_maxabs) d2_maxabs = ad;
    }
    feat[16] = (float)d2_maxabs;

    /* DCT-II first 16 coefficients (orthonormal) */
    const double PI = 3.14159265358979323846;
    for (int k = 0; k < 16; k++) {
        double s = 0.0;
        for (int n = 0; n < 64; n++) {
            s += x_f[n] * cos(PI * k * (n + 0.5) / 64.0);
        }
        if (k == 0) s *= 1.0 / sqrt(64.0);
        else s *= sqrt(2.0 / 64.0);
        feat[17 + k] = (float)s;
    }

    /* Normalize */
    for (int i = 0; i < 33; i++) {
        feat[i] = (feat[i] - f_mean[i]) / f_std[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53464D4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 33 || C != 2 || H != 32) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (2L*F + (long)F*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(hd + 4);
    const float *f_std  = f_mean + F;
    const float *W1     = f_std  + F;
    const float *b1     = W1     + (long)F * H;
    const float *W2     = b1     + H;
    const float *b2     = W2     + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[33], hidden[32], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat, f_mean, f_std);

        /* hidden = ReLU(feat @ W1 + b1) */
        for (int h = 0; h < H; h++) {
            double sum = b1[h];
            for (int f = 0; f < F; f++) sum += feat[f] * W1[(long)f * H + h];
            hidden[h] = (float)(sum > 0.0 ? sum : 0.0);
        }
        /* logits = hidden @ W2 + b2 */
        for (int c = 0; c < C; c++) {
            double sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = (float)sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```