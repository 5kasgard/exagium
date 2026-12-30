```hypothesis
Family: anomfeat-logreg (handcrafted time-series features + logistic regression).
Why: The anomalies (spikes, level shifts, frequency changes) in noisy sinusoids have distinct signatures in simple statistics: spikes → large 1st/2nd differences; level shifts → mean/std change; frequency changes → autocorrelation/zero-crossing shifts. A small set of 12 deterministic features captures these, and logistic regression on them is extremely fast at inference (≈1k ops/item) while matching or beating complex models on this structured task.
Failure signal: Dev accuracy ≤ 0.975 (below best featlog 0.9795) or instructions/item > 5000.
```

```python
"""anomfeat-logreg: handcrafted features for anomaly detection in quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (12): mean, std, min, max, mean|diff1|, max|diff1|, mean|diff2|, max|diff2|,
               zero-crossings (x-mean), autocorr lag1, lag2, lag4.
Logistic regression with Adam (lr=3e-3, L2=1e-4), deterministic seed 1.
Exports: magic 0x414E4F46, n_feat=12, float32 feat_mean[12], feat_std[12], W[12,2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 12
MAGIC = 0x414E4F46  # "ANOF"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    x = X.astype(np.float32)
    # Center for diffs and zero-crossings
    xc = x - x.mean(axis=1, keepdims=True)
    diff1 = x[:, 1:] - x[:, :-1]           # (n, 63)
    diff2 = x[:, 2:] - 2*x[:, 1:-1] + x[:, :-2]  # (n, 62)
    # Autocorrelations
    def acf(lag):
        if lag >= d: return np.zeros(n, np.float32)
        num = (xc[:, :d-lag] * xc[:, lag:]).sum(axis=1)
        den = (xc * xc).sum(axis=1) + 1e-8
        return num / den
    feats = np.empty((n, N_FEAT), np.float32)
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    feats[:, 2] = x.min(axis=1)
    feats[:, 3] = x.max(axis=1)
    feats[:, 4] = np.abs(diff1).mean(axis=1)
    feats[:, 5] = np.abs(diff1).max(axis=1)
    feats[:, 6] = np.abs(diff2).mean(axis=1)
    feats[:, 7] = np.abs(diff2).max(axis=1)
    feats[:, 8] = ((xc[:, 1:] * xc[:, :-1]) < 0).sum(axis=1).astype(np.float32)  # zero crossings
    feats[:, 9] = acf(1)
    feats[:, 10] = acf(2)
    feats[:, 11] = acf(4)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)

    Z = extract_features(X)  # (n, 12)
    # Z-score features using training statistics
    fmean = Z.mean(axis=0)
    fstd = Z.std(axis=0) + 1e-6
    Z = (Z - fmean) / fstd

    n, k = Z.shape
    assert k == N_FEAT
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, n_feat, fmean[12], fstd[12], W[12,2], b[2]
    out = struct.pack("<2i", MAGIC, N_FEAT)
    out += fmean.astype("<f4").tobytes()
    out += fstd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anomfeat-logreg inference: ./infer weights.bin in.rec N
 * 12 handcrafted features -> logistic regression -> class 0/1. */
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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F46 || hd[1] != 12) { fprintf(stderr, "bad weights magic/feat\n"); return 3; }
    const int F = 12, C = 2, D = 64;
    long expected = 8 + 4L * (F * 2 + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *fmean = (const float *)(hd + 2);
    const float *fstd  = fmean + F;
    const float *W     = fstd + F;
    const float *b     = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[F], score[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // Convert to float
        float xf[D];
        for (int j = 0; j < D; j++) xf[j] = (float)xi[j];

        // Mean
        float mean = 0.0f;
        for (int j = 0; j < D; j++) mean += xf[j];
        mean /= D;

        // Std, min, max, centered
        float var = 0.0f, xmin = xf[0], xmax = xf[0];
        float xc[D];
        for (int j = 0; j < D; j++) {
            float v = xf[j];
            xc[j] = v - mean;
            float d = xc[j];
            var += d * d;
            if (v < xmin) xmin = v;
            if (v > xmax) xmax = v;
        }
        float std = sqrtf(var / D + 1e-8f);

        // Differences
        float mad1 = 0.0f, mxd1 = 0.0f;
        float mad2 = 0.0f, mxd2 = 0.0f;
        for (int j = 1; j < D; j++) {
            float d = fabsf(xf[j] - xf[j-1]);
            mad1 += d; if (d > mxd1) mxd1 = d;
        }
        mad1 /= (D - 1);
        for (int j = 2; j < D; j++) {
            float d = fabsf(xf[j] - 2.0f*xf[j-1] + xf[j-2]);
            mad2 += d; if (d > mxd2) mxd2 = d;
        }
        mad2 /= (D - 2);

        // Zero crossings of centered signal
        int zc = 0;
        for (int j = 1; j < D; j++)
            if (xc[j] * xc[j-1] < 0.0f) zc++;

        // Autocorrelations
        float acf1 = 0.0f, acf2 = 0.0f, acf4 = 0.0f;
        float denom = var + 1e-8f;
        for (int j = 0; j < D-1; j++) acf1 += xc[j] * xc[j+1];
        for (int j = 0; j < D-2; j++) acf2 += xc[j] * xc[j+2];
        for (int j = 0; j < D-4; j++) acf4 += xc[j] * xc[j+4];
        acf1 /= denom; acf2 /= denom; acf4 /= denom;

        // Pack features
        float raw[F] = {mean, std, xmin, xmax, mad1, mxd1, mad2, mxd2, (float)zc, acf1, acf2, acf4};

        // Normalize and classify
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < F; f++) {
            float z = (raw[f] - fmean[f]) / fstd[f];
            for (int c = 0; c < C; c++) score[c] += z * W[f * C + c];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```