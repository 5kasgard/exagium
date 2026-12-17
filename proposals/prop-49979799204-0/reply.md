```hypothesis
Family: label-statlog (statistics + logistic regression). The anomaly windows (spikes, level shifts, frequency changes) are well characterized by a few time-series statistics (mean, variance, differences, autocorrelation). A linear model on 10 handcrafted features should capture these patterns with far fewer parameters and lower inference cost than the per-byte linear model. If dev accuracy does not exceed label-linear, the feature set is insufficient for the anomaly types.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544C31   # 'STL1'
NFEAT = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):   # X: (n, 64) uint8 -> (n, NFEAT) float32
    n = X.shape[0]
    f = np.zeros((n, NFEAT), dtype=np.float32)
    x = X.astype(np.float32)
    f[:,0] = x.mean(axis=1)
    f[:,1] = x.std(axis=1)
    f[:,2] = x.min(axis=1)
    f[:,3] = x.max(axis=1)
    d1 = np.diff(x, axis=1)
    ad1 = np.abs(d1)
    f[:,4] = ad1.mean(axis=1)
    f[:,5] = ad1.max(axis=1)
    d2 = np.diff(d1, axis=1)
    ad2 = np.abs(d2)
    f[:,6] = ad2.mean(axis=1)
    f[:,7] = ad2.max(axis=1)
    # autocorr lag 1
    x1 = x[:,:-1]; x2 = x[:,1:]
    mu1 = x1.mean(axis=1, keepdims=True)
    mu2 = x2.mean(axis=1, keepdims=True)
    num = ((x1 - mu1) * (x2 - mu2)).sum(axis=1)
    den = np.sqrt(((x1 - mu1)**2).sum(axis=1) * ((x2 - mu2)**2).sum(axis=1)) + 1e-8
    f[:,8] = num / den
    # autocorr lag 2
    x1 = x[:,:-2]; x2 = x[:,2:]
    mu1 = x1.mean(axis=1, keepdims=True)
    mu2 = x2.mean(axis=1, keepdims=True)
    num = ((x1 - mu1) * (x2 - mu2)).sum(axis=1)
    den = np.sqrt(((x1 - mu1)**2).sum(axis=1) * ((x2 - mu2)**2).sum(axis=1)) + 1e-8
    f[:,9] = num / den
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    F = compute_features(X)
    # standardize features on training set
    f_mu = F.mean(axis=0)
    f_sd = F.std(axis=0) + 1e-8
    Z = ((F - f_mu) / f_sd).astype(np.float32)
    n, k = Z.shape

    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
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
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights.bin
    out = struct.pack("<3i", MAGIC, NFEAT, C)
    out += f_mu.astype("<f4").tobytes()
    out += f_sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 12 || hd[0] != 0x53544C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int NFEAT = hd[1], C = hd[2];
    if (NFEAT != 10 || C != 2) { fprintf(stderr, "bad model dims\n"); return 3; }
    long expect = 12L + 4L * (2L * NFEAT + (long)NFEAT * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *f_mu = (const float *)(hd + 3);
    const float *f_sd = f_mu + NFEAT;
    const float *W = f_sd + NFEAT;
    const float *b = W + (long)NFEAT * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float sum = 0, sum2 = 0;
        float minv = 255, maxv = 0;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float std = sqrtf(sum2 / 64.0f - mean * mean);
        feat[0] = mean; feat[1] = std; feat[2] = minv; feat[3] = maxv;

        float d1_sum = 0, d1_max = 0;
        float prev = xi[0];
        for (int j = 1; j < 64; j++) {
            float d = fabsf(xi[j] - prev);
            d1_sum += d;
            if (d > d1_max) d1_max = d;
            prev = xi[j];
        }
        feat[4] = d1_sum / 63.0f; feat[5] = d1_max;

        float d2_sum = 0, d2_max = 0;
        for (int j = 0; j < 62; j++) {
            float d = fabsf(xi[j+2] - 2.0f*xi[j+1] + xi[j]);
            d2_sum += d;
            if (d > d2_max) d2_max = d;
        }
        feat[6] = d2_sum / 62.0f; feat[7] = d2_max;

        // autocorr lag 1
        float num = 0, den1 = 0, den2 = 0;
        for (int j = 0; j < 63; j++) {
            float a = xi[j] - mean;
            float b = xi[j+1] - mean;
            num += a * b;
            den1 += a * a;
            den2 += b * b;
        }
        feat[8] = (den1 > 0 && den2 > 0) ? num / sqrtf(den1 * den2) : 0.0f;

        // autocorr lag 2
        num = 0; den1 = 0; den2 = 0;
        for (int j = 0; j < 62; j++) {
            float a = xi[j] - mean;
            float b = xi[j+2] - mean;
            num += a * b;
            den1 += a * a;
            den2 += b * b;
        }
        feat[9] = (den1 > 0 && den2 > 0) ? num / sqrtf(den1 * den2) : 0.0f;

        // standardize
        for (int f = 0; f < NFEAT; f++) feat[f] = (feat[f] - f_mu[f]) / f_sd[f];

        // linear scores
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < NFEAT; f++) {
            score[0] += feat[f] * W[f * C + 0];
            score[1] += feat[f] * W[f * C + 1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```