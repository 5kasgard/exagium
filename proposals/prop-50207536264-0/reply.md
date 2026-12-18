```hypothesis
Family: label-feat-linear. Anomalies (spike, level shift, frequency change) manifest in simple time-domain statistics (mean, variance, autocorrelation, differences) more compactly than per-byte weights. A linear model on 13 handcrafted features should match or beat label-linear accuracy with far fewer parameters and lower inference cost. Failure: dev accuracy ≤ label-linear.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100
MAGIC = 0x4C464C31  # "LFL1"
N_FEAT = 13
CLASSES = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float64)
    x = X.astype(np.float64)
    # 1 mean
    f[:,0] = x.mean(axis=1)
    # 2 std
    f[:,1] = x.std(axis=1, ddof=0)
    # first differences
    d1 = x[:,1:] - x[:,:-1]  # (n,63)
    f[:,2] = d1.mean(axis=1)          # 3 mean diff1
    f[:,3] = d1.std(axis=1, ddof=0)   # 4 std diff1
    # second differences
    d2 = d1[:,1:] - d1[:,:-1]         # (n,62)
    f[:,4] = d2.mean(axis=1)          # 5 mean diff2
    f[:,5] = d2.std(axis=1, ddof=0)   # 6 std diff2
    # 7 max, 8 min, 9 range
    f[:,6] = x.max(axis=1)
    f[:,7] = x.min(axis=1)
    f[:,8] = f[:,6] - f[:,7]
    # autocorrelations at lags 1,2,4
    for idx, lag in enumerate([1,2,4]):
        a = x[:,:-lag]
        b = x[:,lag:]
        ma, mb = a.mean(axis=1), b.mean(axis=1)
        sa, sb = a.std(axis=1, ddof=0), b.std(axis=1, ddof=0)
        cov = ((a - ma[:,None]) * (b - mb[:,None])).mean(axis=1)
        corr = cov / (sa * sb + 1e-12)
        f[:,9+idx] = corr
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert X.shape[1] == 64 and card["classes"] == 2

    F = compute_features(X)
    # z-score features on training set
    mu = F.mean(axis=0)
    sd = F.std(axis=0, ddof=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)

    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, CLASSES)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(CLASSES, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, n_feat, classes, mu[13], sd[13], W[13,2], b[2]
    out = struct.pack("<3i", MAGIC, N_FEAT, CLASSES)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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

static void compute_features(const unsigned char *x, float *feat) {
    double sum = 0.0;
    for (int i = 0; i < 64; i++) sum += x[i];
    double mean = sum / 64.0;
    double var = 0.0;
    for (int i = 0; i < 64; i++) { double d = x[i] - mean; var += d * d; }
    double std = sqrt(var / 64.0);
    feat[0] = (float)mean;
    feat[1] = (float)std;

    double d1[63];
    for (int i = 0; i < 63; i++) d1[i] = x[i+1] - x[i];
    double sum_d1 = 0.0;
    for (int i = 0; i < 63; i++) sum_d1 += d1[i];
    double mean_d1 = sum_d1 / 63.0;
    double var_d1 = 0.0;
    for (int i = 0; i < 63; i++) { double d = d1[i] - mean_d1; var_d1 += d * d; }
    double std_d1 = sqrt(var_d1 / 63.0);
    feat[2] = (float)mean_d1;
    feat[3] = (float)std_d1;

    double d2[62];
    for (int i = 0; i < 62; i++) d2[i] = d1[i+1] - d1[i];
    double sum_d2 = 0.0;
    for (int i = 0; i < 62; i++) sum_d2 += d2[i];
    double mean_d2 = sum_d2 / 62.0;
    double var_d2 = 0.0;
    for (int i = 0; i < 62; i++) { double d = d2[i] - mean_d2; var_d2 += d * d; }
    double std_d2 = sqrt(var_d2 / 62.0);
    feat[4] = (float)mean_d2;
    feat[5] = (float)std_d2;

    unsigned char max_v = x[0], min_v = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] > max_v) max_v = x[i];
        if (x[i] < min_v) min_v = x[i];
    }
    feat[6] = (float)max_v;
    feat[7] = (float)min_v;
    feat[8] = (float)(max_v - min_v);

    for (int lag_idx = 0; lag_idx < 3; lag_idx++) {
        int lag = (lag_idx == 0) ? 1 : (lag_idx == 1) ? 2 : 4;
        int m = 64 - lag;
        double sum_a = 0.0, sum_b = 0.0;
        for (int i = 0; i < m; i++) { sum_a += x[i]; sum_b += x[i+lag]; }
        double mean_a = sum_a / m, mean_b = sum_b / m;
        double var_a = 0.0, var_b = 0.0, cov = 0.0;
        for (int i = 0; i < m; i++) {
            double da = x[i] - mean_a;
            double db = x[i+lag] - mean_b;
            var_a += da * da;
            var_b += db * db;
            cov += da * db;
        }
        double std_a = sqrt(var_a / m);
        double std_b = sqrt(var_b / m);
        double corr = (std_a * std_b > 1e-12) ? cov / (std_a * std_b * m) : 0.0;
        feat[9 + lag_idx] = (float)corr;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x4C464C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hdr[1], C = hdr[2];
    if (n_feat != 13 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int expected = 12 + n_feat * 2 * 4 + n_feat * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %d\n", nw, expected); return 3; }

    const float *mu = (const float *)(hdr + 3);
    const float *sd = mu + n_feat;
    const float *W = sd + n_feat;
    const float *b = W + n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[13], zn[13], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < n_feat; j++) zn[j] = (feat[j] - mu[j]) / sd[j];
        for (int c = 0; c < C; c++) { scores[c] = b[c]; }
        for (int j = 0; j < n_feat; j++) {
            float z = zn[j];
            for (int c = 0; c < C; c++) scores[c] += z * W[j * C + c];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```