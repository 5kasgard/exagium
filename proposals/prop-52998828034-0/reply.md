```hypothesis
Family: tsfeat (time-series handcrafted features + tiny MLP). The 64-sample quantized sinusoids have three known anomaly types (spike, level shift, frequency change) that map to specific statistical signatures. A curated set of 25 temporal features (mean/std per half, max diff, zero-crossings, autocorrelations, quantiles, spike counts) captures these signatures with minimal parameters. A 25→32→2 MLP on normalized features should exceed label-linear's 0.9695 at far lower cost (≈2k params vs 64×256×C tables). Failure: dev accuracy ≤0.9695 or instructions/item >20k.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
N_FEAT, N_HID = 25, 32
MAGIC = 0x5453464D  # "TSFM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), np.float32)
    x = X.astype(np.float32)
    # 0: global mean
    f[:, 0] = x.mean(axis=1)
    # 1: global std
    f[:, 1] = x.std(axis=1)
    # 2: mean first half (0-31)
    f[:, 2] = x[:, :32].mean(axis=1)
    # 3: mean second half (32-63)
    f[:, 3] = x[:, 32:].mean(axis=1)
    # 4: std first half
    f[:, 4] = x[:, :32].std(axis=1)
    # 5: std second half
    f[:, 5] = x[:, 32:].std(axis=1)
    # 6: max abs diff (spike)
    diff = np.abs(x[:, 1:] - x[:, :-1])
    f[:, 6] = diff.max(axis=1)
    # 7: max value
    f[:, 7] = x.max(axis=1)
    # 8: min value
    f[:, 8] = x.min(axis=1)
    # 9: zero crossing rate (after centering)
    xc = x - x.mean(axis=1, keepdims=True)
    zc = ((xc[:, 1:] * xc[:, :-1]) < 0).sum(axis=1)
    f[:, 9] = zc.astype(np.float32)
    # 10: autocorr lag 1
    x1 = xc[:, :-1]; x2 = xc[:, 1:]
    num = (x1 * x2).sum(axis=1)
    den = np.sqrt((x1*x1).sum(axis=1) * (x2*x2).sum(axis=1)) + 1e-8
    f[:, 10] = num / den
    # 11: autocorr lag 2
    x1 = xc[:, :-2]; x2 = xc[:, 2:]
    num = (x1 * x2).sum(axis=1)
    den = np.sqrt((x1*x1).sum(axis=1) * (x2*x2).sum(axis=1)) + 1e-8
    f[:, 11] = num / den
    # 12: high-freq energy (sum of squared diffs)
    f[:, 12] = (diff * diff).sum(axis=1)
    # 13: skewness
    m3 = ((x - x.mean(axis=1, keepdims=True))**3).mean(axis=1)
    f[:, 13] = m3 / (x.std(axis=1)**3 + 1e-8)
    # 14: kurtosis (excess)
    m4 = ((x - x.mean(axis=1, keepdims=True))**4).mean(axis=1)
    f[:, 14] = m4 / (x.std(axis=1)**4 + 1e-8) - 3.0
    # 15: 25th percentile
    f[:, 15] = np.percentile(x, 25, axis=1)
    # 16: 75th percentile
    f[:, 16] = np.percentile(x, 75, axis=1)
    # 17: IQR
    f[:, 17] = f[:, 16] - f[:, 15]
    # 18: max first half
    f[:, 18] = x[:, :32].max(axis=1)
    # 19: max second half
    f[:, 19] = x[:, 32:].max(axis=1)
    # 20: min first half
    f[:, 20] = x[:, :32].min(axis=1)
    # 21: min second half
    f[:, 21] = x[:, 32:].min(axis=1)
    # 22: spike count (|diff| > 3*std_diff)
    std_diff = diff.std(axis=1, keepdims=True) + 1e-8
    f[:, 22] = (diff > 3 * std_diff).sum(axis=1).astype(np.float32)
    # 23: level shift (mean_second - mean_first)
    f[:, 23] = f[:, 3] - f[:, 2]
    # 24: freq change (zc_second - zc_first)
    zc1 = ((xc[:, 1:32] * xc[:, :31]) < 0).sum(axis=1)
    zc2 = ((xc[:, 33:] * xc[:, 32:-1]) < 0).sum(axis=1)
    f[:, 24] = (zc2 - zc1).astype(np.float32)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2 and X.shape[1] == 64

    F = extract_features(X)
    rng = np.random.default_rng(SEED)

    # normalize features
    f_mean = F.mean(axis=0).astype(np.float32)
    f_std = F.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)

    n, k = Z.shape
    assert k == N_FEAT

    # init MLP
    W1 = (rng.uniform(-1, 1, (k, N_HID)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(N_HID, np.float32)
    W2 = (rng.uniform(-1, 1, (N_HID, C)) * math.sqrt(6.0 / N_HID)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = softmax_grad(h @ W2 + b2, yy)
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # save weights
    out = struct.pack("<5i", MAGIC, N_FEAT, N_HID, C, 0)  # last 0 reserved
    out += f_mean.tobytes() + f_std.tobytes()
    out += W1.tobytes() + b1.tobytes() + W2.tobytes() + b2.tobytes()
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
    if (nw < 20 || hd[0] != 0x5453464D) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], n_hid = hd[2], n_class = hd[3];
    if (n_feat != 25 || n_hid != 32 || n_class != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expect = 20L + 4L * (2 * n_feat + n_feat * n_hid + n_hid + n_hid * n_class + n_class);
    if (nw != expect) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expect); return 3; }

    const float *f_mean = (const float *)(hd + 5);
    const float *f_std = f_mean + n_feat;
    const float *W1 = f_std + n_feat;
    const float *b1 = W1 + n_feat * n_hid;
    const float *W2 = b1 + n_hid;
    const float *b2 = W2 + n_hid * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[25], hid[32], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float sum = 0, sum2 = 0;
        for (int j = 0; j < 64; j++) { float v = xi[j]; sum += v; sum2 += v*v; }
        float mean = sum / 64.0f;
        float std = sqrtf(fmaxf(sum2/64.0f - mean*mean, 0.0f));

        float sum1 = 0, sum2_1 = 0, sum2_2 = 0;
        for (int j = 0; j < 32; j++) { float v = xi[j]; sum1 += v; sum2_1 += v*v; }
        for (int j = 32; j < 64; j++) { float v = xi[j]; sum2 += v; sum2_2 += v*v; }
        float mean1 = sum1 / 32.0f, mean2 = sum2 / 32.0f;
        float std1 = sqrtf(fmaxf(sum2_1/32.0f - mean1*mean1, 0.0f));
        float std2 = sqrtf(fmaxf(sum2_2/32.0f - mean2*mean2, 0.0f));

        float max_diff = 0, maxv = xi[0], minv = xi[0];
        for (int j = 1; j < 64; j++) {
            float d = fabsf(xi[j] - xi[j-1]); if (d > max_diff) max_diff = d;
            if (xi[j] > maxv) maxv = xi[j]; if (xi[j] < minv) minv = xi[j];
        }

        // centered
        float xc[64];
        for (int j = 0; j < 64; j++) xc[j] = xi[j] - mean;
        int zc = 0, zc1 = 0, zc2 = 0;
        for (int j = 1; j < 64; j++) if (xc[j] * xc[j-1] < 0) zc++;
        for (int j = 1; j < 32; j++) if (xc[j] * xc[j-1] < 0) zc1++;
        for (int j = 33; j < 64; j++) if (xc[j] * xc[j-1] < 0) zc2++;

        float ac1_num = 0, ac1_den1 = 0, ac1_den2 = 0;
        for (int j = 1; j < 64; j++) { ac1_num += xc[j]*xc[j-1]; ac1_den1 += xc[j]*xc[j]; ac1_den2 += xc[j-1]*xc[j-1]; }
        float ac1 = ac1_num / (sqrtf(ac1_den1*ac1_den2) + 1e-8f);

        float ac2_num = 0, ac2_den1 = 0, ac2_den2 = 0;
        for (int j = 2; j < 64; j++) { ac2_num += xc[j]*xc[j-2]; ac2_den1 += xc[j]*xc[j]; ac2_den2 += xc[j-2]*xc[j-2]; }
        float ac2 = ac2_num / (sqrtf(ac2_den1*ac2_den2) + 1e-8f);

        float hf_energy = 0;
        for (int j = 1; j < 64; j++) { float d = xi[j] - xi[j-1]; hf_energy += d*d; }

        // skewness, kurtosis
        float m3 = 0, m4 = 0;
        for (int j = 0; j < 64; j++) { float d = xc[j]; m3 += d*d*d; m4 += d*d*d*d; }
        m3 /= 64.0f; m4 /= 64.0f;
        float v = std*std + 1e-8f;
        float skew = m3 / (v * std + 1e-8f);
        float kurt = m4 / (v*v + 1e-8f) - 3.0f;

        // percentiles via sorting 64 values
        uint8_t sorted[64];
        memcpy(sorted, xi, 64);
        for (int a = 0; a < 63; a++)
            for (int b = a+1; b < 64; b++)
                if (sorted[a] > sorted[b]) { uint8_t t=sorted[a]; sorted[a]=sorted[b]; sorted[b]=t; }
        float q25 = sorted[15], q75 = sorted[47], iqr = q75 - q25;

        float max1 = xi[0], max2 = xi[32], min1 = xi[0], min2 = xi[32];
        for (int j = 1; j < 32; j++) { if (xi[j] > max1) max1 = xi[j]; if (xi[j] < min1) min1 = xi[j]; }
        for (int j = 33; j < 64; j++) { if (xi[j] > max2) max2 = xi[j]; if (xi[j] < min2) min2 = xi[j]; }

        float std_diff = 0;
        { float md = 0; for (int j=1;j<64;j++) md += fabsf(xi[j]-xi[j-1]); md/=63.0f;
          for (int j=1;j<64;j++) { float d = fabsf(xi[j]-xi[j-1]) - md; std_diff += d*d; }
          std_diff = sqrtf(std_diff/63.0f + 1e-8f); }
        int spike_cnt = 0;
        for (int j = 1; j < 64; j++) if (fabsf(xi[j]-xi[j-1]) > 3*std_diff) spike_cnt++;

        float level_shift = mean2 - mean1;
        float freq_change = (float)(zc2 - zc1);

        // pack features
        feat[0] = mean; feat[1] = std; feat[2] = mean1; feat[3] = mean2;
        feat[4] = std1; feat[5] = std2; feat[6] = max_diff; feat[7] = maxv;
        feat[8] = minv; feat[9] = (float)zc; feat[10] = ac1; feat[11] = ac2;
        feat[12] = hf_energy; feat[13] = skew; feat[14] = kurt; feat[15] = q25;
        feat[16] = q75; feat[17] = iqr; feat[18] = max1; feat[19] = max2;
        feat[20] = min1; feat[21] = min2; feat[22] = (float)spike_cnt;
        feat[23] = level_shift; feat[24] = freq_change;

        // normalize
        for (int j = 0; j < 25; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];

        // W1: 25x32, b1: 32
        for (int h = 0; h < 32; h++) {
            float acc = b1[h];
            for (int j = 0; j < 25; j++) acc += feat[j] * W1[j*32 + h];
            hid[h] = acc > 0 ? acc : 0;
        }
        // W2: 32x2, b2: 2
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 32; h++) acc += hid[h] * W2[h*2 + c];
            score[c] = acc;
        }
        unsigned char best = score[1] > score[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```