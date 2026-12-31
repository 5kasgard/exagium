```hypothesis
Family: anofeat (anomaly features + logistic regression). The task is detecting spikes, level shifts, and frequency changes in 64-sample quantized sinusoids. Hand-crafted time-series features (autocorrelation, differences, local means) capture these anomalies better than per-byte linear models, while staying extremely fast: ~21 features computed in one pass, then a dot product. Beats label-linear (0.9695) and approaches conv (0.9655) at far lower cost. Fails if feature set misses the specific anomaly signatures or quantization destroys signal.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # 'ANOF'
N_FEAT = 21

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X, global_mean):
    # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float32) - global_mean  # center
    feat = np.zeros((n, N_FEAT), dtype=np.float32)
    for i in range(n):
        xi = x[i]
        # 0: sum_x
        s = xi.sum()
        feat[i, 0] = s
        # 1: sum_x2
        feat[i, 1] = (xi * xi).sum()
        # 2: sum_abs_x
        feat[i, 2] = np.abs(xi).sum()
        # 3: max_abs_x
        feat[i, 3] = np.abs(xi).max()
        # first differences
        d1 = xi[1:] - xi[:-1]
        # 4: sum_diff1
        feat[i, 4] = d1.sum()
        # 5: sum_diff1_2
        feat[i, 5] = (d1 * d1).sum()
        # 6: max_abs_diff1
        feat[i, 6] = np.abs(d1).max()
        # second differences
        d2 = xi[2:] - 2 * xi[1:-1] + xi[:-2]
        # 7: max_abs_diff2
        feat[i, 7] = np.abs(d2).max()
        # autocorrelations (unnormalized)
        x2 = (xi * xi).sum() + 1e-6
        # 8: lag1
        feat[i, 8] = (xi[:-1] * xi[1:]).sum()
        # 9: lag2
        feat[i, 9] = (xi[:-2] * xi[2:]).sum()
        # 10: lag4
        feat[i, 10] = (xi[:-4] * xi[4:]).sum()
        # 11: lag8
        feat[i, 11] = (xi[:-8] * xi[8:]).sum()
        # 12: lag16
        feat[i, 12] = (xi[:-16] * xi[16:]).sum()
        # 13: zero crossings of d1
        feat[i, 13] = ((d1[:-1] * d1[1:]) < 0).sum()
        # 14: slope numerator (sum i*xi)
        feat[i, 14] = (np.arange(64, dtype=np.float32) * xi).sum()
        # 15: first half sum
        feat[i, 15] = xi[:32].sum()
        # 16: second half sum
        feat[i, 16] = xi[32:].sum()
        # 17-20: quarter sums
        feat[i, 17] = xi[0:16].sum()
        feat[i, 18] = xi[16:32].sum()
        feat[i, 19] = xi[32:48].sum()
        feat[i, 20] = xi[48:64].sum()
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X.shape[1] == 64 and C == 2

    rng = np.random.default_rng(SEED)
    global_mean = float(X.mean())

    Z = extract_features(X, global_mean)
    # standardize features
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (Z - f_mean) / f_std

    n, k = Z.shape
    assert k == N_FEAT

    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = sg(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, n_feat, n_class, global_mean, f_mean[21], f_std[21], W[21,2], b[2]
    out = struct.pack("<4i f", MAGIC, N_FEAT, C, global_mean)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 4 + 4 + 4 + 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hdr[1], C = hdr[2];
    if (n_feat != 21 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    float *pf = (float *)(hdr + 4);
    float global_mean = pf[0];
    float *f_mean = pf + 1;
    float *f_std = pf + 1 + n_feat;
    float *W = pf + 1 + 2 * n_feat;
    float *b = W + (long)n_feat * C;
    long expected = 4 + 4 + 4 + 4 + 4L * (1 + 2 * n_feat + (long)n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[21], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to centered float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j] - global_mean;

        // 0: sum_x
        float sum_x = 0, sum_x2 = 0, sum_abs_x = 0, max_abs_x = 0;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum_x += v;
            sum_x2 += v * v;
            float av = v >= 0 ? v : -v;
            sum_abs_x += av;
            if (av > max_abs_x) max_abs_x = av;
        }
        feat[0] = sum_x;
        feat[1] = sum_x2;
        feat[2] = sum_abs_x;
        feat[3] = max_abs_x;

        // first differences
        float d1[63];
        float sum_d1 = 0, sum_d1_2 = 0, max_abs_d1 = 0;
        for (int j = 0; j < 63; j++) {
            float v = xf[j+1] - xf[j];
            d1[j] = v;
            sum_d1 += v;
            sum_d1_2 += v * v;
            float av = v >= 0 ? v : -v;
            if (av > max_abs_d1) max_abs_d1 = av;
        }
        feat[4] = sum_d1;
        feat[5] = sum_d1_2;
        feat[6] = max_abs_d1;

        // second differences
        float max_abs_d2 = 0;
        for (int j = 0; j < 62; j++) {
            float v = xf[j+2] - 2*xf[j+1] + xf[j];
            float av = v >= 0 ? v : -v;
            if (av > max_abs_d2) max_abs_d2 = av;
        }
        feat[7] = max_abs_d2;

        // autocorrelations
        feat[8] = feat[9] = feat[10] = feat[11] = feat[12] = 0;
        for (int j = 0; j < 63; j++) feat[8] += xf[j] * xf[j+1];
        for (int j = 0; j < 62; j++) feat[9] += xf[j] * xf[j+2];
        for (int j = 0; j < 60; j++) feat[10] += xf[j] * xf[j+4];
        for (int j = 0; j < 56; j++) feat[11] += xf[j] * xf[j+8];
        for (int j = 0; j < 48; j++) feat[12] += xf[j] * xf[j+16];

        // zero crossings of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0) zc++;
        feat[13] = (float)zc;

        // slope numerator
        float sum_i_xi = 0;
        for (int j = 0; j < 64; j++) sum_i_xi += (float)j * xf[j];
        feat[14] = sum_i_xi;

        // half sums
        float sum_first = 0, sum_second = 0;
        for (int j = 0; j < 32; j++) sum_first += xf[j];
        for (int j = 32; j < 64; j++) sum_second += xf[j];
        feat[15] = sum_first;
        feat[16] = sum_second;

        // quarter sums
        feat[17] = feat[18] = feat[19] = feat[20] = 0;
        for (int j = 0; j < 16; j++) feat[17] += xf[j];
        for (int j = 16; j < 32; j++) feat[18] += xf[j];
        for (int j = 32; j < 48; j++) feat[19] += xf[j];
        for (int j = 48; j < 64; j++) feat[20] += xf[j];

        // normalize and classify
        for (int c = 0; c < 2; c++) score[c] = b[c];
        for (int f = 0; f < 21; f++) {
            float z = (feat[f] - f_mean[f]) / f_std[f];
            score[0] += z * W[f * 2 + 0];
            score[1] += z * W[f * 2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```