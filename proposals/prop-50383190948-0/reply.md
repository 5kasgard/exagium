```hypothesis
Family: label-anomfeat (handcrafted temporal/spectral features + logistic regression).
Why: The anomalies (spike, level shift, frequency change) have distinct signatures in simple time-domain statistics (differences, halves, autocorrelation) that raw per-byte linear models miss. A fixed ~12-feature extractor captures these invariants; logistic regression on top is still O(1) per item and far smaller than label-linear's 64*256 table.
Failure signal: Dev accuracy <= label-linear (i.e., features don't help) or inference cost > 2x label-linear.
```

```python
"""label-anomfeat: handcrafted features for 64-sample anomaly windows + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic(0x414E4F4D) nfeat:int32 C:int32
  mean[nfeat]:float32 std[nfeat]:float32
  W[nfeat*C]:float32 (row-major) b[C]:float32
"""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.03, 1e-4, 64, 600000, 100
N_SAMPLES = 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float32)
    feats = np.zeros((n, 12), np.float32)
    # 0: mean
    feats[:,0] = x.mean(axis=1)
    # 1: std
    feats[:,1] = x.std(axis=1)
    # 2: min
    feats[:,2] = x.min(axis=1)
    # 3: max
    feats[:,3] = x.max(axis=1)
    # first differences
    d1 = x[:,1:] - x[:,:-1]  # (n,63)
    ad1 = np.abs(d1)
    # 4: mean |d1|
    feats[:,4] = ad1.mean(axis=1)
    # 5: max |d1|
    feats[:,5] = ad1.max(axis=1)
    # second differences
    d2 = x[:,2:] - 2*x[:,1:-1] + x[:,:-2]  # (n,62)
    ad2 = np.abs(d2)
    # 6: mean |d2|
    feats[:,6] = ad2.mean(axis=1)
    # 7: max |d2|
    feats[:,7] = ad2.max(axis=1)
    # 8: zero crossings of d1
    zc = ((d1[:,:-1] * d1[:,1:]) < 0).sum(axis=1)
    feats[:,8] = zc.astype(np.float32)
    # 9: mean first half - mean second half
    feats[:,9] = x[:,:32].mean(axis=1) - x[:,32:].mean(axis=1)
    # 10: std first half - std second half
    feats[:,10] = x[:,:32].std(axis=1) - x[:,32:].std(axis=1)
    # 11: autocorr lag 1 (normalized)
    xc = x - x.mean(axis=1, keepdims=True)
    num = (xc[:,:-1] * xc[:,1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1) + 1e-6
    feats[:,11] = num / den
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X.shape[1] == 64

    F = extract_features(X)
    n, nfeat = F.shape

    # standardize
    fmean = F.mean(axis=0)
    fstd = F.std(axis=0) + 1e-6
    Z = (F - fmean) / fstd

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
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
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    out = struct.pack("<3i", 0x414E4F4D, nfeat, C)
    out += fmean.astype("<f4").tobytes()
    out += fstd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Computes 12 handcrafted features per 64-byte window, standardizes, linear + argmax. */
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
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int nfeat = (int32_t)(wb[4] | wb[5]<<8 | wb[6]<<16 | wb[7]<<24);
    int C = (int32_t)(wb[8] | wb[9]<<8 | wb[10]<<16 | wb[11]<<24);
    if (nfeat != 12 || C != 2) { fprintf(stderr, "unexpected nfeat/C\n"); return 3; }
    size_t expect = 12 + 4L*nfeat*2 + 4L*nfeat*C + 4L*C;
    if (nw != (long)expect) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expect); return 3; }

    const float *fmean = (const float*)(wb + 12);
    const float *fstd  = fmean + nfeat;
    const float *W = fstd + nfeat;
    const float *b = W + nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], z[12], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* convert to float */
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        /* 0: mean */
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        feat[0] = sum / 64.0f;

        /* 1: std */
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - feat[0]; var += d*d; }
        feat[1] = sqrtf(var / 64.0f);

        /* 2: min, 3: max */
        float mn = xf[0], mx = xf[0];
        for (int j = 1; j < 64; j++) { if (xf[j] < mn) mn = xf[j]; if (xf[j] > mx) mx = xf[j]; }
        feat[2] = mn; feat[3] = mx;

        /* first differences */
        float d1[63], ad1[63];
        for (int j = 0; j < 63; j++) { d1[j] = xf[j+1] - xf[j]; ad1[j] = fabsf(d1[j]); }

        /* 4: mean |d1| */
        float sum_ad1 = 0.0f, max_ad1 = 0.0f;
        for (int j = 0; j < 63; j++) { sum_ad1 += ad1[j]; if (ad1[j] > max_ad1) max_ad1 = ad1[j]; }
        feat[4] = sum_ad1 / 63.0f;
        /* 5: max |d1| */
        feat[5] = max_ad1;

        /* second differences */
        float d2[62], ad2[62];
        for (int j = 0; j < 62; j++) { d2[j] = xf[j+2] - 2.0f*xf[j+1] + xf[j]; ad2[j] = fabsf(d2[j]); }

        /* 6: mean |d2| */
        float sum_ad2 = 0.0f, max_ad2 = 0.0f;
        for (int j = 0; j < 62; j++) { sum_ad2 += ad2[j]; if (ad2[j] > max_ad2) max_ad2 = ad2[j]; }
        feat[6] = sum_ad2 / 62.0f;
        /* 7: max |d2| */
        feat[7] = max_ad2;

        /* 8: zero crossings of d1 */
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0.0f) zc++;
        feat[8] = (float)zc;

        /* 9: mean first half - mean second half */
        float sum_fh = 0.0f, sum_sh = 0.0f;
        for (int j = 0; j < 32; j++) sum_fh += xf[j];
        for (int j = 32; j < 64; j++) sum_sh += xf[j];
        feat[9] = sum_fh/32.0f - sum_sh/32.0f;

        /* 10: std first half - std second half */
        float mean_fh = sum_fh/32.0f, mean_sh = sum_sh/32.0f;
        float var_fh = 0.0f, var_sh = 0.0f;
        for (int j = 0; j < 32; j++) { float d = xf[j] - mean_fh; var_fh += d*d; }
        for (int j = 32; j < 64; j++) { float d = xf[j] - mean_sh; var_sh += d*d; }
        feat[10] = sqrtf(var_fh/32.0f) - sqrtf(var_sh/32.0f);

        /* 11: autocorr lag 1 */
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - feat[0];
        float num = 0.0f, den = 0.0f;
        for (int j = 0; j < 63; j++) num += xc[j] * xc[j+1];
        for (int j = 0; j < 64; j++) den += xc[j] * xc[j];
        feat[11] = num / (den + 1e-6f);

        /* standardize */
        for (int f = 0; f < 12; f++) z[f] = (feat[f] - fmean[f]) / fstd[f];

        /* linear scores */
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < 12; f++) {
            score[0] += z[f] * W[f*2 + 0];
            score[1] += z[f] * W[f*2 + 1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```