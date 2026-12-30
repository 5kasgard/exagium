```hypothesis
Family: feat-logit12 (logistic regression on 12 handcrafted temporal features).
Why: The anomalies are spike (large diff1), level shift (large diff2), frequency change (autocorr/zero-crossings). Raw-byte linear models miss these temporal patterns; a full MLP/CNN is expensive. 12 features (mean, std, max|diff1|, max|diff2|, autocorr lag1/2, zero-crossing rate, skewness, kurtosis, MAD, high/low freq energy) capture all three types with O(64) work. Logistic regression on standardized features should exceed label-linear's 0.9695 at ~5k instructions/item.
Failure: dev accuracy ≤0.970 or instructions >10000/item.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # 'ANOF'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):
    n, d = X.shape
    assert d == 64
    Xf = X.astype(np.float32)
    feats = np.zeros((n, 12), np.float32)
    feats[:,0] = Xf.mean(axis=1)
    feats[:,1] = Xf.std(axis=1)
    diff1 = np.abs(Xf[:,1:] - Xf[:,:-1])
    feats[:,2] = diff1.max(axis=1)
    diff2 = np.abs(Xf[:,2:] - 2*Xf[:,1:-1] + Xf[:,:-2])
    feats[:,3] = diff2.max(axis=1)
    x = Xf - feats[:,0:1]
    den = (x*x).sum(axis=1) + 1e-8
    feats[:,4] = (x[:,:-1] * x[:,1:]).sum(axis=1) / den
    feats[:,5] = (x[:,:-2] * x[:,2:]).sum(axis=1) / den
    feats[:,6] = ((x[:,:-1] * x[:,1:]) < 0).sum(axis=1) / 63.0
    m2 = (x**2).mean(axis=1)
    m3 = (x**3).mean(axis=1)
    m4 = (x**4).mean(axis=1)
    feats[:,7] = m3 / (m2**1.5 + 1e-8)
    feats[:,8] = m4 / (m2**2 + 1e-8) - 3.0
    med = np.median(x, axis=1)
    mad = np.median(np.abs(x - med[:,None]), axis=1)
    feats[:,9] = mad
    feats[:,10] = (diff2**2).sum(axis=1)
    feats[:,11] = (diff1**2).sum(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)
    F = compute_features(X)
    n, nfeat = F.shape
    fmean = F.mean(axis=0).astype(np.float32)
    fstd = F.std(axis=0).astype(np.float32)
    fstd[fstd == 0] = 1.0
    Z = (F - fmean) / fstd
    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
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
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, nfeat, C)
    out += fmean.tobytes() + fstd.tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x414E4F46) { fprintf(stderr, "bad magic\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    if (nfeat != 12 || nclass != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    float *fmean = (float *)(wb + 12);
    float *fstd = fmean + nfeat;
    float *weight = fstd + nfeat;
    float *bias = weight + nfeat * nclass;
    long expected = 12 + (long)nfeat * 4 * 2 + (long)nfeat * nclass * 4 + (long)nclass * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], z[12], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        float mean = 0;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;
        feat[0] = mean;

        float var = 0;
        for (int j = 0; j < 64; j++) { float d = xf[j] - mean; var += d*d; }
        var /= 64.0f;
        feat[1] = sqrtf(var + 1e-8f);

        float max_diff1 = 0;
        for (int j = 0; j < 63; j++) { float d = fabsf(xf[j+1] - xf[j]); if (d > max_diff1) max_diff1 = d; }
        feat[2] = max_diff1;

        float max_diff2 = 0;
        for (int j = 0; j < 62; j++) { float d = fabsf(xf[j+2] - 2*xf[j+1] + xf[j]); if (d > max_diff2) max_diff2 = d; }
        feat[3] = max_diff2;

        float xdm[64];
        for (int j = 0; j < 64; j++) xdm[j] = xf[j] - mean;
        float den = 0;
        for (int j = 0; j < 64; j++) den += xdm[j]*xdm[j];
        den += 1e-8f;
        float num1 = 0, num2 = 0;
        for (int j = 0; j < 63; j++) num1 += xdm[j] * xdm[j+1];
        for (int j = 0; j < 62; j++) num2 += xdm[j] * xdm[j+2];
        feat[4] = num1 / den;
        feat[5] = num2 / den;

        int zc = 0;
        for (int j = 0; j < 63; j++) if (xdm[j] * xdm[j+1] < 0) zc++;
        feat[6] = (float)zc / 63.0f;

        float m2 = 0, m3 = 0, m4 = 0;
        for (int j = 0; j < 64; j++) {
            float d = xdm[j];
            float d2 = d*d;
            m2 += d2;
            m3 += d2*d;
            m4 += d2*d2;
        }
        m2 /= 64.0f; m3 /= 64.0f; m4 /= 64.0f;
        feat[7] = m3 / (powf(m2, 1.5f) + 1e-8f);
        feat[8] = m4 / (m2*m2 + 1e-8f) - 3.0f;

        float sorted[64];
        memcpy(sorted, xdm, 64*sizeof(float));
        for (int j = 1; j < 64; j++) {
            float key = sorted[j];
            int k2 = j - 1;
            while (k2 >= 0 && sorted[k2] > key) { sorted[k2+1] = sorted[k2]; k2--; }
            sorted[k2+1] = key;
        }
        float med = (sorted[31] + sorted[32]) * 0.5f;
        float mad_vals[64];
        for (int j = 0; j < 64; j++) mad_vals[j] = fabsf(xdm[j] - med);
        for (int j = 1; j < 64; j++) {
            float key = mad_vals[j];
            int k2 = j - 1;
            while (k2 >= 0 && mad_vals[k2] > key) { mad_vals[k2+1] = mad_vals[k2]; k2--; }
            mad_vals[k2+1] = key;
        }
        feat[9] = (mad_vals[31] + mad_vals[32]) * 0.5f;

        float hf = 0;
        for (int j = 0; j < 62; j++) { float d = xf[j+2] - 2*xf[j+1] + xf[j]; hf += d*d; }
        feat[10] = hf;

        float lf = 0;
        for (int j = 0; j < 63; j++) { float d = xf[j+1] - xf[j]; lf += d*d; }
        feat[11] = lf;

        for (int f = 0; f < 12; f++) z[f] = (feat[f] - fmean[f]) / fstd[f];

        for (int c = 0; c < 2; c++) {
            float s = bias[c];
            for (int f = 0; f < 12; f++) s += z[f] * weight[f * 2 + c];
            score[c] = s;
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```