```hypothesis
Family: anomfeat (anomaly-specific handcrafted features + linear classifier).
Why: The anomalies are spike, level shift, and frequency change in a sinusoid. A small set of time-domain features (mean, std, range, first/second difference stats, zero-crossing rate, low-lag autocorrelations, high-frequency energy) captures these distortions. A linear model on 12 normalized features is extremely cheap at inference (≈12*2 mul-adds) and should exceed label-linear's 0.9695.
Failure sign: Dev accuracy ≤ 0.9695 or instructions/item > 5000.
```

```python
"""anomfeat: handcrafted anomaly features + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # 'ANOF'
N_FEAT = 12

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x):  # x: (n, 64) uint8
    # Convert to float centered at zero (original scaling: (val+4)/8*255)
    f = (x.astype(np.float64) - 128.0) * (8.0 / 255.0)  # now in ~[-4,4]
    n = f.shape[0]
    feat = np.zeros((n, N_FEAT), dtype=np.float64)
    # 0: mean
    feat[:, 0] = f.mean(axis=1)
    # 1: std
    feat[:, 1] = f.std(axis=1)
    # 2: range (max-min)
    feat[:, 2] = f.max(axis=1) - f.min(axis=1)
    # First differences
    d1 = f[:, 1:] - f[:, :-1]  # (n, 63)
    # 3: mean of d1
    feat[:, 3] = d1.mean(axis=1)
    # 4: std of d1
    feat[:, 4] = d1.std(axis=1)
    # 5: max absolute d1
    feat[:, 5] = np.abs(d1).max(axis=1)
    # 6: zero-crossing rate of d1 (sign changes / 62)
    zc = ((d1[:, :-1] * d1[:, 1:]) < 0).sum(axis=1)
    feat[:, 6] = zc / 62.0
    # Second differences
    d2 = d1[:, 1:] - d1[:, :-1]  # (n, 62)
    # 7: mean of d2
    feat[:, 7] = d2.mean(axis=1)
    # 8: std of d2
    feat[:, 8] = d2.std(axis=1)
    # 9: max absolute d2
    feat[:, 9] = np.abs(d2).max(axis=1)
    # 10: high-frequency energy (sum of squared d2)
    feat[:, 10] = (d2 * d2).sum(axis=1)
    # 11: autocorrelation at lag 1 of mean-centered signal
    fc = f - feat[:, 0:1]
    num = (fc[:, :-1] * fc[:, 1:]).sum(axis=1)
    den = (fc * fc).sum(axis=1) + 1e-12
    feat[:, 11] = num / den
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    X = extract_features(X_bytes)  # (n, 12)
    n, d = X.shape
    assert d == N_FEAT
    # Normalize features (z-score) on training set
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    # Linear model: W (d, C), b (C)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Pack weights: magic, n_feat, n_class, mu[12], sd[12], W[12*2], b[2] (all float32 little-endian)
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anomfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1). */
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F46) { fprintf(stderr, "bad magic\n"); return 3; }
    int nf = hd[1], nc = hd[2];
    if (nf != 12 || nc != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (nf + nf + nf * nc + nc);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + nf;
    const float *W = sd + nf;
    const float *b = W + nf * nc;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], score[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // Convert to float centered: (byte - 128) * 8/255
        float f[64];
        for (int j = 0; j < 64; j++) f[j] = (xi[j] - 128.0f) * (8.0f / 255.0f);
        // Feature 0: mean
        float sum = 0.0f; for (int j = 0; j < 64; j++) sum += f[j];
        feat[0] = sum / 64.0f;
        // Feature 1: std
        float var = 0.0f; for (int j = 0; j < 64; j++) { float d = f[j] - feat[0]; var += d * d; }
        feat[1] = sqrtf(var / 64.0f);
        // Feature 2: range
        float mn = f[0], mx = f[0]; for (int j = 1; j < 64; j++) { if (f[j] < mn) mn = f[j]; if (f[j] > mx) mx = f[j]; }
        feat[2] = mx - mn;
        // First differences d1[63]
        float d1[63]; for (int j = 0; j < 63; j++) d1[j] = f[j+1] - f[j];
        // Feature 3: mean d1
        float sum_d1 = 0.0f; for (int j = 0; j < 63; j++) sum_d1 += d1[j];
        feat[3] = sum_d1 / 63.0f;
        // Feature 4: std d1
        float var_d1 = 0.0f; for (int j = 0; j < 63; j++) { float d = d1[j] - feat[3]; var_d1 += d * d; }
        feat[4] = sqrtf(var_d1 / 63.0f);
        // Feature 5: max abs d1
        float max_abs_d1 = 0.0f; for (int j = 0; j < 63; j++) { float a = fabsf(d1[j]); if (a > max_abs_d1) max_abs_d1 = a; }
        feat[5] = max_abs_d1;
        // Feature 6: zero-crossing rate of d1
        int zc = 0; for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0.0f) zc++;
        feat[6] = zc / 62.0f;
        // Second differences d2[62]
        float d2[62]; for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];
        // Feature 7: mean d2
        float sum_d2 = 0.0f; for (int j = 0; j < 62; j++) sum_d2 += d2[j];
        feat[7] = sum_d2 / 62.0f;
        // Feature 8: std d2
        float var_d2 = 0.0f; for (int j = 0; j < 62; j++) { float d = d2[j] - feat[7]; var_d2 += d * d; }
        feat[8] = sqrtf(var_d2 / 62.0f);
        // Feature 9: max abs d2
        float max_abs_d2 = 0.0f; for (int j = 0; j < 62; j++) { float a = fabsf(d2[j]); if (a > max_abs_d2) max_abs_d2 = a; }
        feat[9] = max_abs_d2;
        // Feature 10: high-frequency energy (sum of squared d2)
        float hf = 0.0f; for (int j = 0; j < 62; j++) hf += d2[j] * d2[j];
        feat[10] = hf;
        // Feature 11: autocorrelation at lag 1 of mean-centered signal
        float fc[64]; for (int j = 0; j < 64; j++) fc[j] = f[j] - feat[0];
        float num = 0.0f, den = 0.0f; for (int j = 0; j < 63; j++) num += fc[j] * fc[j+1];
        for (int j = 0; j < 64; j++) den += fc[j] * fc[j];
        feat[11] = (den > 1e-12f) ? num / den : 0.0f;
        // Normalize
        for (int j = 0; j < 12; j++) {
            float s = sd[j];
            feat[j] = (s > 0.0f) ? (feat[j] - mu[j]) / s : 0.0f;
        }
        // Linear classification
        for (int c = 0; c < 2; c++) {
            float sc = b[c];
            for (int j = 0; j < 12; j++) sc += feat[j] * W[j * 2 + c];
            score[c] = sc;
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```