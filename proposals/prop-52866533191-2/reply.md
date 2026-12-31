```hypothesis
Family: label-featlr (feature-based logistic regression). The anomaly types (spike, level shift, frequency change) in quantized sinusoids produce distinct statistical signatures in 64-sample windows. Handcrafted features (mean, std, autocorrelations, difference statistics, half-window comparisons) capture these efficiently. A linear model on ~20 normalized features should match or beat label-linear (0.9695) at far lower cost (~2k instructions/item). Failure: dev accuracy ≤ 0.9695 or instructions > 10k/item.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    n, d = X.shape
    assert d == 64
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    xc = x - x.mean(axis=1, keepdims=True)
    # 0: mean
    f[:, 0] = x.mean(axis=1)
    # 1: std
    f[:, 1] = x.std(axis=1)
    # 2: max - min
    f[:, 2] = x.max(axis=1) - x.min(axis=1)
    # 3: max abs deviation from median
    med = np.median(x, axis=1)
    f[:, 3] = np.abs(x - med[:, None]).max(axis=1)
    # 4: mean abs deviation from median
    f[:, 4] = np.abs(x - med[:, None]).mean(axis=1)
    # 5: lag-1 autocorrelation
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1) + 1e-8
    f[:, 5] = num / den
    # 6: lag-2 autocorrelation
    num = (xc[:, :-2] * xc[:, 2:]).sum(axis=1)
    f[:, 6] = num / den
    # 7: mean of first differences
    diff1 = x[:, 1:] - x[:, :-1]
    f[:, 7] = diff1.mean(axis=1)
    # 8: std of first differences
    f[:, 8] = diff1.std(axis=1)
    # 9: max of first differences (spike indicator)
    f[:, 9] = diff1.max(axis=1)
    # 10: min of first differences
    f[:, 10] = diff1.min(axis=1)
    # 11: mean of second differences
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    f[:, 11] = diff2.mean(axis=1)
    # 12: std of second differences
    f[:, 12] = diff2.std(axis=1)
    # 13: zero-crossing rate of centered signal
    zc = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1)
    f[:, 13] = zc / 63.0
    # 14: high-frequency energy (sum of squared second differences)
    f[:, 14] = (diff2 * diff2).sum(axis=1)
    # 15: mean of first half (samples 0-31)
    f[:, 15] = x[:, :32].mean(axis=1)
    # 16: mean of second half (samples 32-63)
    f[:, 16] = x[:, 32:].mean(axis=1)
    # 17: std of first half
    f[:, 17] = x[:, :32].std(axis=1)
    # 18: std of second half
    f[:, 18] = x[:, 32:].std(axis=1)
    # 19: max absolute value
    f[:, 19] = np.abs(x).max(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    F = extract_features(X)
    n, k = F.shape
    assert k == N_FEAT

    # Normalize features using training statistics
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)

    # Logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sg(S):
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
            g = sg(z @ W + b)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export: magic, d, N_FEAT, C; mu[N_FEAT], sd[N_FEAT], W[N_FEAT][C], b[C]
    magic = 0x46454C52  # "FELR"
    out = struct.pack("<4i", magic, X.shape[1], N_FEAT, C)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454C52) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], NF = hd[2], C = hd[3];
    if (d != 64 || NF != 20 || C != 2 ||
        nw != 16 + 4L * (NF + NF + (long)NF * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + NF;
    const float *W = sd + NF;
    const float *b = W + (long)NF * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20], z[20], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = xi[j];

        // Mean
        float mean = 0;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;

        // Centered
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xf[j] - mean;

        // Std
        float var = 0;
        for (int j = 0; j < 64; j++) var += xc[j] * xc[j];
        var /= 64.0f;
        float std = sqrtf(var + 1e-8f);

        // Max, min
        float xmax = xf[0], xmin = xf[0];
        for (int j = 1; j < 64; j++) {
            if (xf[j] > xmax) xmax = xf[j];
            if (xf[j] < xmin) xmin = xf[j];
        }

        // Median (approximate via sorting 64 values)
        float xsorted[64];
        memcpy(xsorted, xf, 64 * sizeof(float));
        for (int a = 0; a < 63; a++)
            for (int b = a + 1; b < 64; b++)
                if (xsorted[b] < xsorted[a]) { float t = xsorted[a]; xsorted[a] = xsorted[b]; xsorted[b] = t; }
        float med = (xsorted[31] + xsorted[32]) * 0.5f;

        // Max abs deviation from median, mean abs deviation from median
        float max_ad = 0, mean_ad = 0;
        for (int j = 0; j < 64; j++) {
            float ad = fabsf(xf[j] - med);
            if (ad > max_ad) max_ad = ad;
            mean_ad += ad;
        }
        mean_ad /= 64.0f;

        // Autocorrelations
        float den = var * 64.0f + 1e-8f;
        float num1 = 0, num2 = 0;
        for (int j = 0; j < 63; j++) num1 += xc[j] * xc[j + 1];
        for (int j = 0; j < 62; j++) num2 += xc[j] * xc[j + 2];
        float ac1 = num1 / den;
        float ac2 = num2 / den;

        // First differences
        float diff1[63];
        float sum_d1 = 0, sum_d1_sq = 0, max_d1 = -1e9, min_d1 = 1e9;
        for (int j = 0; j < 63; j++) {
            diff1[j] = xf[j + 1] - xf[j];
            sum_d1 += diff1[j];
            sum_d1_sq += diff1[j] * diff1[j];
            if (diff1[j] > max_d1) max_d1 = diff1[j];
            if (diff1[j] < min_d1) min_d1 = diff1[j];
        }
        float mean_d1 = sum_d1 / 63.0f;
        float std_d1 = sqrtf(sum_d1_sq / 63.0f - mean_d1 * mean_d1 + 1e-8f);

        // Second differences
        float diff2[62];
        float sum_d2 = 0, sum_d2_sq = 0;
        for (int j = 0; j < 62; j++) {
            diff2[j] = diff1[j + 1] - diff1[j];
            sum_d2 += diff2[j];
            sum_d2_sq += diff2[j] * diff2[j];
        }
        float mean_d2 = sum_d2 / 62.0f;
        float std_d2 = sqrtf(sum_d2_sq / 62.0f - mean_d2 * mean_d2 + 1e-8f);

        // Zero-crossing rate
        int zc = 0;
        for (int j = 0; j < 63; j++) if (xc[j] * xc[j + 1] < 0) zc++;
        float zcr = zc / 63.0f;

        // High-frequency energy
        float hf_energy = 0;
        for (int j = 0; j < 62; j++) hf_energy += diff2[j] * diff2[j];

        // Half-window stats
        float mean_h1 = 0, mean_h2 = 0, var_h1 = 0, var_h2 = 0;
        for (int j = 0; j < 32; j++) mean_h1 += xf[j];
        for (int j = 32; j < 64; j++) mean_h2 += xf[j];
        mean_h1 /= 32.0f; mean_h2 /= 32.0f;
        for (int j = 0; j < 32; j++) var_h1 += (xf[j] - mean_h1) * (xf[j] - mean_h1);
        for (int j = 32; j < 64; j++) var_h2 += (xf[j] - mean_h2) * (xf[j] - mean_h2);
        float std_h1 = sqrtf(var_h1 / 32.0f + 1e-8f);
        float std_h2 = sqrtf(var_h2 / 32.0f + 1e-8f);

        // Max absolute value
        float max_abs = 0;
        for (int j = 0; j < 64; j++) {
            float a = fabsf(xf[j]);
            if (a > max_abs) max_abs = a;
        }

        // Pack features
        feat[0] = mean;
        feat[1] = std;
        feat[2] = xmax - xmin;
        feat[3] = max_ad;
        feat[4] = mean_ad;
        feat[5] = ac1;
        feat[6] = ac2;
        feat[7] = mean_d1;
        feat[8] = std_d1;
        feat[9] = max_d1;
        feat[10] = min_d1;
        feat[11] = mean_d2;
        feat[12] = std_d2;
        feat[13] = zcr;
        feat[14] = hf_energy;
        feat[15] = mean_h1;
        feat[16] = mean_h2;
        feat[17] = std_h1;
        feat[18] = std_h2;
        feat[19] = max_abs;

        // Normalize and compute logits
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int f = 0; f < NF; f++) {
            z[f] = (feat[f] - mu[f]) / sd[f];
            for (int c = 0; c < C; c++) logits[c] += z[f] * W[(long)f * C + c];
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```