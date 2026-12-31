```hypothesis
Family: label-featlog (feature-based logistic regression).  
Why: The anomaly windows are 64-sample quantized sinusoids with rare (10%) injected spikes, level shifts, or frequency changes. Raw per-byte linear models ignore temporal structure. Hand-crafted features (mean, std, differences, autocorrelations, zero-crossings, energy) capture these anomalies explicitly. A linear model on 16 such features should exceed label-linear accuracy while being far cheaper at inference (16 mul-adds vs 64*256 table lookups).  
Failure sign: Dev accuracy ≤ label-linear baseline (≈0.95) or inference cost > 500 instructions/item.
```

```python
"""label-featlog: feature-based logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (16 per 64-byte window):
  0 mean, 1 std, 2 max, 3 min, 4 max|diff1|, 5 max|diff2|,
  6 mean|diff1|, 7 mean|diff2|, 8 autocorr1, 9 autocorr2,
 10 autocorr3, 11 autocorr4, 12 zero_crossings, 13 peak_count,
 14 energy, 15 slope (last-first).
Dequantize: x = (byte/255.0)*8 - 4. Normalize features (train mean/std).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x46454C47, uint32 nfeat=16, ncls=2,
  float32 feat_mean[16], feat_std[16], W[16*2], b[2] (all little-endian)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454C47  # "FELG"
NFEAT = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # bytes_arr: (n, 64) uint8 -> (n, 64) float32
    return (bytes_arr.astype(np.float32) / 255.0 * 8.0 - 4.0)

def compute_features(X):  # X: (n, 64) float32
    n = X.shape[0]
    feats = np.zeros((n, NFEAT), np.float32)
    for i in range(n):
        x = X[i]
        d1 = np.diff(x)
        d2 = np.diff(d1)
        feats[i, 0] = x.mean()
        feats[i, 1] = x.std()
        feats[i, 2] = x.max()
        feats[i, 3] = x.min()
        feats[i, 4] = np.abs(d1).max()
        feats[i, 5] = np.abs(d2).max()
        feats[i, 6] = np.abs(d1).mean()
        feats[i, 7] = np.abs(d2).mean()
        # autocorrelations at lags 1..4
        xm = x - x.mean()
        denom = (xm * xm).sum() or 1.0
        for lag in range(1, 5):
            feats[i, 7 + lag] = (xm[:-lag] * xm[lag:]).sum() / denom
        # zero crossings of demeaned signal
        zc = ((xm[:-1] * xm[1:]) < 0).sum()
        feats[i, 12] = zc
        # peak count (local maxima)
        peaks = ((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])).sum()
        feats[i, 13] = peaks
        feats[i, 14] = (x * x).sum()
        feats[i, 15] = x[-1] - x[0]
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    X = dequantize(X_bytes)
    F = compute_features(X)  # (n, 16)

    # normalize features
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (F - f_mean) / f_std  # (n, 16)

    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    out = struct.pack("<3I", MAGIC, NFEAT, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-featlog inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized sinusoid). Output: 1 byte class (0/1).
 * Weights format: magic 0x46454C47, uint32 nfeat=16, ncls=2,
 *   float32 feat_mean[16], feat_std[16], W[16*2], b[2].
 * Features computed on dequantized float (x = byte/255*8 - 4). */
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
    if (nw < 4 + 4 + 4 + 16*4 + 16*4 + 16*2*4 + 2*4) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x46454C47 || hdr[1] != 16 || hdr[2] != 2) { fprintf(stderr, "bad weights header\n"); return 3; }
    const float *f_mean = (const float *)(hdr + 3);
    const float *f_std  = f_mean + 16;
    const float *W      = f_std + 16;
    const float *b      = W + 16 * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // dequantize to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = xi[j] / 255.0f * 8.0f - 4.0f;

        // compute 16 features
        float d1[63], d2[62];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];

        feat[0] = feat[1] = feat[2] = feat[3] = 0;
        for (int j = 0; j < 64; j++) {
            feat[0] += xf[j];
            feat[2] = fmaxf(feat[2], xf[j]);
            feat[3] = fminf(feat[3], xf[j]);
        }
        feat[0] /= 64.0f;
        for (int j = 0; j < 64; j++) feat[1] += (xf[j] - feat[0]) * (xf[j] - feat[0]);
        feat[1] = sqrtf(feat[1] / 64.0f);

        feat[4] = feat[5] = feat[6] = feat[7] = 0;
        for (int j = 0; j < 63; j++) {
            float ad = fabsf(d1[j]);
            feat[4] = fmaxf(feat[4], ad);
            feat[6] += ad;
        }
        feat[6] /= 63.0f;
        for (int j = 0; j < 62; j++) {
            float ad = fabsf(d2[j]);
            feat[5] = fmaxf(feat[5], ad);
            feat[7] += ad;
        }
        feat[7] /= 62.0f;

        // autocorrelations lags 1..4
        float xm[64], denom = 0;
        for (int j = 0; j < 64; j++) { xm[j] = xf[j] - feat[0]; denom += xm[j] * xm[j]; }
        if (denom == 0) denom = 1.0f;
        for (int lag = 1; lag <= 4; lag++) {
            float num = 0;
            for (int j = 0; j < 64 - lag; j++) num += xm[j] * xm[j + lag];
            feat[7 + lag] = num / denom;
        }

        // zero crossings
        int zc = 0;
        for (int j = 0; j < 63; j++) if (xm[j] * xm[j+1] < 0) zc++;
        feat[12] = (float)zc;

        // peak count
        int peaks = 0;
        for (int j = 1; j < 63; j++) if (xf[j] > xf[j-1] && xf[j] > xf[j+1]) peaks++;
        feat[13] = (float)peaks;

        // energy
        float energy = 0;
        for (int j = 0; j < 64; j++) energy += xf[j] * xf[j];
        feat[14] = energy;

        // slope
        feat[15] = xf[63] - xf[0];

        // normalize
        for (int j = 0; j < 16; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];

        // linear scores
        for (int c = 0; c < 2; c++) {
            float sum = b[c];
            for (int j = 0; j < 16; j++) sum += feat[j] * W[j * 2 + c];
            scores[c] = sum;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```