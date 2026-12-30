```hypothesis
Family: anofeat-linear (hand-crafted anomaly features + logistic regression).
Why: The anomalies are specific temporal patterns (spike, level shift, frequency change) in 64-sample sinusoids. A small set of robust statistics (mean, variance, max |Δ|, max |Δ²|, zero-crossings, autocorrelation, energy ratios) captures these with far fewer parameters than a per-byte linear model, yielding higher accuracy at lower compute.
Failure signal: Dev accuracy ≤ 0.9695 (label-linear) or instructions/item > 5000.
```

```python
"""anofeat-linear: hand-crafted features for 64-sample anomaly windows + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  magic 0x414E4F46 ("ANOF"), n_feat (int32), F (int32=10)
  float32 feat_mean[F], feat_std[F], weight[F], bias (float32)"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 10  # number of hand-crafted features
MAGIC = 0x414E4F46  # "ANOF"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8 -> (n, F) float32
    n = X.shape[0]
    x = X.astype(np.float32)
    # 1. mean
    f0 = x.mean(axis=1)
    # 2. variance
    f1 = x.var(axis=1)
    # first and second differences
    d1 = x[:, 1:] - x[:, :-1]           # (n, 63)
    d2 = d1[:, 1:] - d1[:, :-1]         # (n, 62)
    # 3. max |d1|
    f2 = np.abs(d1).max(axis=1)
    # 4. max |d2|
    f3 = np.abs(d2).max(axis=1)
    # 5. mean |d1|
    f4 = np.abs(d1).mean(axis=1)
    # 6. mean |d2|
    f5 = np.abs(d2).mean(axis=1)
    # 7. zero crossings of d1 (sign changes)
    f6 = ((d1[:, :-1] * d1[:, 1:]) < 0).sum(axis=1).astype(np.float32)
    # 8. autocorrelation of d1 at lag 1 (normalized)
    num = (d1[:, :-1] * d1[:, 1:]).sum(axis=1)
    den = (d1 * d1).sum(axis=1) + 1e-8
    f7 = num / den
    # 9. high-frequency energy (sum d2^2)
    f8 = (d2 * d2).sum(axis=1)
    # 10. low-frequency energy (sum d1^2)
    f9 = (d1 * d1).sum(axis=1)
    return np.column_stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9]).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    Z = compute_features(X)  # (n, F)
    # standardize features on training set
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    # logistic regression weights
    W = (rng.uniform(-1, 1, F) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.float32(0.0)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sigmoid_grad(logits, yy):
        # logits: (batch,), yy: (batch,)
        p = 1.0 / (1.0 + np.exp(-logits))
        p[np.arange(len(yy)), yy] -= 1.0
        return (p / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = sigmoid_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum()
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    out = struct.pack("<3i", MAGIC, F, F)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anofeat-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x414E4F46, F, F, float32 mu[F], sd[F], W[F], bias. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1];
    if (F != 10) { fprintf(stderr, "unexpected feature count %d\n", F); return 3; }
    int expected = 12 + 4 * (2L * F + F + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %d\n", nw, expected); return 3; }
    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + F;
    const float *W  = sd + F;
    const float  b  = W[F];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 1. mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        feat[0] = sum / 64.0f;

        // 2. variance
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - feat[0]; var += d * d; }
        feat[1] = var / 64.0f;

        // first and second differences
        float d1[63], d2[62];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];

        // 3. max |d1|
        float max_d1 = 0.0f;
        for (int j = 0; j < 63; j++) { float a = fabsf(d1[j]); if (a > max_d1) max_d1 = a; }
        feat[2] = max_d1;

        // 4. max |d2|
        float max_d2 = 0.0f;
        for (int j = 0; j < 62; j++) { float a = fabsf(d2[j]); if (a > max_d2) max_d2 = a; }
        feat[3] = max_d2;

        // 5. mean |d1|
        float sum_abs_d1 = 0.0f;
        for (int j = 0; j < 63; j++) sum_abs_d1 += fabsf(d1[j]);
        feat[4] = sum_abs_d1 / 63.0f;

        // 6. mean |d2|
        float sum_abs_d2 = 0.0f;
        for (int j = 0; j < 62; j++) sum_abs_d2 += fabsf(d2[j]);
        feat[5] = sum_abs_d2 / 62.0f;

        // 7. zero crossings of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0.0f) zc++;
        feat[6] = (float)zc;

        // 8. autocorrelation of d1 at lag 1
        float num = 0.0f, den = 0.0f;
        for (int j = 0; j < 62; j++) num += d1[j] * d1[j+1];
        for (int j = 0; j < 63; j++) den += d1[j] * d1[j];
        feat[7] = (den > 0.0f) ? num / den : 0.0f;

        // 9. high-frequency energy (sum d2^2)
        float e_high = 0.0f;
        for (int j = 0; j < 62; j++) e_high += d2[j] * d2[j];
        feat[8] = e_high;

        // 10. low-frequency energy (sum d1^2)
        float e_low = 0.0f;
        for (int j = 0; j < 63; j++) e_low += d1[j] * d1[j];
        feat[9] = e_low;

        // standardize and compute logit
        float logit = b;
        for (int f = 0; f < F; f++) {
            float z = (feat[f] - mu[f]) / sd[f];
            logit += z * W[f];
        }
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```