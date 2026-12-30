```hypothesis
Family: customfeat (handcrafted statistical/spectral features + logistic regression).
Why: Anomalies (spike, level shift, frequency change) alter distribution, autocorrelation, and spectral content of the 64-sample sinusoids. A small set of interpretable features captures these effects; logistic regression is fast, deterministic, and works well with normalized features.
Failure: If dev accuracy ≤ 0.9695 (label-linear) or inference cost > 10k instructions/item, the model is not competitive.
```

```python
"""customfeat: handcrafted features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x43555346 ('CUSF'), int32 nfeat, float32 mean[nfeat], std[nfeat], w[nfeat], bias."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 25  # 4 stats + 5 autocorr + 3 diff1 + 3 diff2 + 10 dft mags

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    # arr: (N, 64) uint8 -> (N, 64) float32, centered around 0, range ~[-4,4]
    return (arr.astype(np.float32) - 127.5) / 255.0 * 8.0

def extract_features(X_float):
    # X_float: (N, 64)
    N = X_float.shape[0]
    feats = np.zeros((N, N_FEAT), dtype=np.float32)
    for i in range(N):
        v = X_float[i]
        mu = v.mean()
        sd = v.std()
        feats[i, 0] = mu
        feats[i, 1] = sd
        feats[i, 2] = v.min()
        feats[i, 3] = v.max()
        u = v - mu
        u2 = (u * u).sum()
        if u2 > 0:
            for lag in range(1, 6):
                feats[i, 3 + lag] = (u[:-lag] * u[lag:]).sum() / u2
        else:
            feats[i, 4:9] = 0.0
        d1 = np.diff(u)
        feats[i, 9] = d1.mean()
        feats[i, 10] = d1.std()
        feats[i, 11] = np.abs(d1).max()
        d2 = np.diff(d1)
        feats[i, 12] = d2.mean()
        feats[i, 13] = d2.std()
        feats[i, 14] = np.abs(d2).max()
        # DFT magnitudes for bins 1..10
        for b in range(1, 11):
            ang = 2.0 * math.pi * b * np.arange(64) / 64.0
            re = (u * np.cos(ang)).sum()
            im = (u * np.sin(ang)).sum()
            feats[i, 14 + b] = math.sqrt(re * re + im * im)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    X_float = bytes_to_float(X_bytes)
    Z = extract_features(X_float)
    n, d = Z.shape
    assert d == N_FEAT

    # Normalize features
    mu = Z.mean(axis=0)
    sigma = Z.std(axis=0)
    sigma[sigma == 0] = 1.0
    Z_norm = (Z - mu) / sigma

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    w = rng.normal(0, 0.01, size=d).astype(np.float32)
    b = np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            logits = z @ w + b
            logits -= logits.max()
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum()
            grad = probs.copy()
            grad[np.arange(len(yy)), yy] -= 1.0
            grad /= len(yy)
            gw = z.T @ grad + L2 * w
            gb = grad.sum()
            t += 1
            # Adam update for w
            m_w = 0.9 * m_w + 0.1 * gw
            v_w = 0.999 * v_w + 0.001 * gw * gw
            m_w_hat = m_w / (1 - 0.9 ** t)
            v_w_hat = v_w / (1 - 0.999 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + 1e-8)
            # Adam update for b
            m_b = 0.9 * m_b + 0.1 * gb
            v_b = 0.999 * v_b + 0.001 * gb * gb
            m_b_hat = m_b / (1 - 0.9 ** t)
            v_b_hat = v_b / (1 - 0.999 ** t)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + 1e-8)

    # Save weights
    magic = 0x43555346  # 'CUSF'
    out = struct.pack("<2i", magic, d)
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* customfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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

#define N_FEAT 25
#define PI 3.14159265358979323846f

static void compute_features(const unsigned char *bytes, const float *mean, const float *std,
                             float *feat_norm) {
    float v[64];
    for (int i = 0; i < 64; i++) {
        v[i] = (bytes[i] - 127.5f) / 255.0f * 8.0f;
    }
    float mu = 0.0f, sd = 0.0f, vmin = v[0], vmax = v[0];
    for (int i = 0; i < 64; i++) {
        mu += v[i];
        if (v[i] < vmin) vmin = v[i];
        if (v[i] > vmax) vmax = v[i];
    }
    mu /= 64.0f;
    for (int i = 0; i < 64; i++) {
        float d = v[i] - mu;
        sd += d * d;
    }
    sd = sqrtf(sd / 64.0f);

    float u[64];
    for (int i = 0; i < 64; i++) u[i] = v[i] - mu;

    float u2 = 0.0f;
    for (int i = 0; i < 64; i++) u2 += u[i] * u[i];

    float raw_feat[N_FEAT];
    raw_feat[0] = mu;
    raw_feat[1] = sd;
    raw_feat[2] = vmin;
    raw_feat[3] = vmax;

    if (u2 > 0.0f) {
        for (int lag = 1; lag <= 5; lag++) {
            float sum = 0.0f;
            for (int i = 0; i < 64 - lag; i++) sum += u[i] * u[i + lag];
            raw_feat[3 + lag] = sum / u2;
        }
    } else {
        for (int lag = 1; lag <= 5; lag++) raw_feat[3 + lag] = 0.0f;
    }

    float d1[63];
    for (int i = 0; i < 63; i++) d1[i] = u[i + 1] - u[i];
    float m1 = 0.0f, s1 = 0.0f, a1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        m1 += d1[i];
        float ad = fabsf(d1[i]);
        if (ad > a1) a1 = ad;
    }
    m1 /= 63.0f;
    for (int i = 0; i < 63; i++) {
        float d = d1[i] - m1;
        s1 += d * d;
    }
    s1 = sqrtf(s1 / 63.0f);
    raw_feat[9] = m1;
    raw_feat[10] = s1;
    raw_feat[11] = a1;

    float d2[62];
    for (int i = 0; i < 62; i++) d2[i] = d1[i + 1] - d1[i];
    float m2 = 0.0f, s2 = 0.0f, a2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        m2 += d2[i];
        float ad = fabsf(d2[i]);
        if (ad > a2) a2 = ad;
    }
    m2 /= 62.0f;
    for (int i = 0; i < 62; i++) {
        float d = d2[i] - m2;
        s2 += d * d;
    }
    s2 = sqrtf(s2 / 62.0f);
    raw_feat[12] = m2;
    raw_feat[13] = s2;
    raw_feat[14] = a2;

    for (int b = 1; b <= 10; b++) {
        float re = 0.0f, im = 0.0f;
        for (int n = 0; n < 64; n++) {
            float ang = 2.0f * PI * b * n / 64.0f;
            re += u[n] * cosf(ang);
            im += u[n] * sinf(ang);
        }
        raw_feat[14 + b] = sqrtf(re * re + im * im);
    }

    for (int i = 0; i < N_FEAT; i++) {
        feat_norm[i] = (raw_feat[i] - mean[i]) / std[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x43555346) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1];
    if (d != N_FEAT) { fprintf(stderr, "bad feature count %d\n", d); return 3; }
    long expected = 8 + 4L * d * 3 + 4;  // magic, d, mean[d], std[d], w[d], bias
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 2);
    const float *std  = mean + d;
    const float *w    = std + d;
    const float *bias = w + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat_norm[N_FEAT];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, mean, std, feat_norm);
        float score = bias[0];
        for (int j = 0; j < d; j++) score += feat_norm[j] * w[j];
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```