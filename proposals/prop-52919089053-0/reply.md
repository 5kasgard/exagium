```hypothesis
Family: label-stat. Computes 14 statistical features per 64-byte window (moments, extremes, differences, autocorrelations) and feeds them to a tiny MLP (8 ReLU units). Anomalies (spike, level shift, frequency change) manifest strongly in these global/local statistics, so a small MLP on them should beat per-position linear models at similar CPU cost (≈150 FLOPs/item). Failure: dev accuracy ≤ label-linear.
```
```python
import json, math, struct, sys
import numpy as np

H = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"
FEAT_DIM = 14

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(rec):
    x = np.frombuffer(rec, dtype=np.uint8).astype(np.float32)
    n = len(x)
    # 1 mean, 2 std
    mu = x.mean()
    sd = x.std()
    if sd == 0: sd = 1.0
    # 3 skewness, 4 kurtosis
    z = (x - mu) / sd
    skew = (z**3).mean()
    kurt = (z**4).mean() - 3.0
    # 5 max, 6 min, 7 range
    mx = x.max()
    mn = x.min()
    rng = mx - mn
    # 8 number of local maxima (strict)
    lmax = 0
    for i in range(1, n-1):
        if x[i] > x[i-1] and x[i] > x[i+1]:
            lmax += 1
    # first differences
    d1 = x[1:] - x[:-1]
    # 9 mean d1, 10 std d1
    mu1 = d1.mean()
    sd1 = d1.std()
    if sd1 == 0: sd1 = 1.0
    # second differences
    d2 = d1[1:] - d1[:-1]
    # 11 mean d2, 12 std d2
    mu2 = d2.mean()
    sd2 = d2.std()
    if sd2 == 0: sd2 = 1.0
    # 13 autocorr lag1, 14 autocorr lag2
    xc = x - mu
    denom = (xc*xc).sum()
    if denom == 0:
        ac1 = ac2 = 0.0
    else:
        ac1 = (xc[:-1] * xc[1:]).sum() / denom
        ac2 = (xc[:-2] * xc[2:]).sum() / denom
    return np.array([mu, sd, skew, kurt, mx, mn, rng, lmax,
                     mu1, sd1, mu2, sd2, ac1, ac2], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    recs_in = records(sys.argv[2])
    recs_key = records(sys.argv[3])
    X = np.stack([compute_features(r) for r in recs_in], axis=0)  # (n, 14)
    y = np.array([r[0] for r in recs_key], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == FEAT_DIM

    # z-score features over training set
    f_mu = X.mean(axis=0)
    f_sd = X.std(axis=0)
    f_sd[f_sd == 0] = 1.0
    Z = ((X - f_mu) / f_sd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = H if H else C
    W1 = (rng.uniform(-1, 1, (d, W)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    if H:
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0),
                         h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, d, H, C, f_mu[14], f_sd[14], W1[d][W], b1[W], (W2[H][C], b2[C])
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += f_mu.astype("<f4").tobytes()
    out += f_sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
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

static void compute_features(const unsigned char *rec, float *feat) {
    const int n = 64;
    float x[64];
    for (int i = 0; i < n; i++) x[i] = (float)rec[i];

    // mean, std
    float mu = 0.0f;
    for (int i = 0; i < n; i++) mu += x[i];
    mu /= n;
    float sd = 0.0f;
    for (int i = 0; i < n; i++) { float d = x[i] - mu; sd += d*d; }
    sd = sqrtf(sd / n);
    if (sd == 0.0f) sd = 1.0f;

    // skewness, kurtosis
    float skew = 0.0f, kurt = 0.0f;
    for (int i = 0; i < n; i++) {
        float z = (x[i] - mu) / sd;
        float z2 = z*z, z3 = z2*z, z4 = z3*z;
        skew += z3; kurt += z4;
    }
    skew /= n; kurt = kurt / n - 3.0f;

    // max, min, range
    float mx = x[0], mn = x[0];
    for (int i = 1; i < n; i++) { if (x[i] > mx) mx = x[i]; if (x[i] < mn) mn = x[i]; }
    float rng = mx - mn;

    // local maxima
    int lmax = 0;
    for (int i = 1; i < n-1; i++) if (x[i] > x[i-1] && x[i] > x[i+1]) lmax++;

    // first differences
    float d1[63];
    for (int i = 0; i < 63; i++) d1[i] = x[i+1] - x[i];
    float mu1 = 0.0f;
    for (int i = 0; i < 63; i++) mu1 += d1[i];
    mu1 /= 63;
    float sd1 = 0.0f;
    for (int i = 0; i < 63; i++) { float d = d1[i] - mu1; sd1 += d*d; }
    sd1 = sqrtf(sd1 / 63);
    if (sd1 == 0.0f) sd1 = 1.0f;

    // second differences
    float d2[62];
    for (int i = 0; i < 62; i++) d2[i] = d1[i+1] - d1[i];
    float mu2 = 0.0f;
    for (int i = 0; i < 62; i++) mu2 += d2[i];
    mu2 /= 62;
    float sd2 = 0.0f;
    for (int i = 0; i < 62; i++) { float d = d2[i] - mu2; sd2 += d*d; }
    sd2 = sqrtf(sd2 / 62);
    if (sd2 == 0.0f) sd2 = 1.0f;

    // autocorr lag1, lag2
    float xc[64];
    for (int i = 0; i < n; i++) xc[i] = x[i] - mu;
    float denom = 0.0f;
    for (int i = 0; i < n; i++) denom += xc[i]*xc[i];
    float ac1 = 0.0f, ac2 = 0.0f;
    if (denom != 0.0f) {
        for (int i = 0; i < 63; i++) ac1 += xc[i] * xc[i+1];
        for (int i = 0; i < 62; i++) ac2 += xc[i] * xc[i+2];
        ac1 /= denom; ac2 /= denom;
    }

    feat[0] = mu; feat[1] = sd; feat[2] = skew; feat[3] = kurt;
    feat[4] = mx; feat[5] = mn; feat[6] = rng; feat[7] = (float)lmax;
    feat[8] = mu1; feat[9] = sd1; feat[10] = mu2; feat[11] = sd2;
    feat[12] = ac1; feat[13] = ac2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (d != 14 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L*(2*d + (long)d*W + W + (H ? (long)H*C + C : 0));
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *f_mu = (const float *)(hd + 4);
    const float *f_sd = f_mu + d;
    const float *W1 = f_sd + d;
    const float *b1 = W1 + (long)d * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[14], z[14], acc[16], sc[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < d; j++) z[j] = (feat[j] - f_mu[j]) / f_sd[j];

        for (int w = 0; w < W; w++) {
            float sum = b1[w];
            for (int j = 0; j < d; j++) sum += z[j] * W1[(long)j * W + w];
            acc[w] = sum;
        }
        const float *out_scores = acc;
        if (H) {
            for (int c = 0; c < C; c++) sc[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) sc[c] += h * W2[(long)u * C + c];
            }
            out_scores = sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (out_scores[c] > out_scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```