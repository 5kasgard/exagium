```hypothesis
Family: featlin (feature-based linear). Extract 16 time-domain features per 64-sample window (moments, differences, autocorrelations, zero-crossings, spike counts) then train logistic regression. Anomalies are spikes, level shifts, frequency changes — all captured by these features. Beats raw-byte linear (0.9695) by giving the classifier the right sufficient statistics; inference is ~16*64 FLOPs, cheaper than CNN. Fails if features are insufficiently discriminative (dev accuracy ≤ 0.97).
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # "FEAT"
N_FEAT = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    for i in range(n):
        xi = x[i]
        mu = xi.mean()
        sd = xi.std()
        if sd == 0:
            sd = 1.0
        f[i, 0] = mu
        f[i, 1] = sd
        f[i, 2] = xi.max() - xi.min()
        diff = xi[1:] - xi[:-1]
        f[i, 3] = diff.max()
        f[i, 4] = diff.min()
        f[i, 5] = np.abs(diff).mean()
        diff2 = diff[1:] - diff[:-1]
        f[i, 6] = diff2.max()
        f[i, 7] = diff2.min()
        f[i, 8] = np.abs(diff2).mean()
        zc = ((diff[1:] * diff[:-1]) < 0).sum()
        f[i, 9] = zc / 63.0
        # autocorr lag 1, 2
        xc = xi - mu
        var = (xc * xc).sum()
        if var > 0:
            f[i, 10] = (xc[1:] * xc[:-1]).sum() / var
            f[i, 11] = (xc[2:] * xc[:-2]).sum() / var
        else:
            f[i, 10] = f[i, 11] = 0.0
        # skewness, kurtosis
        m3 = (xc**3).mean()
        m4 = (xc**4).mean()
        f[i, 12] = m3 / (sd**3) if sd > 0 else 0.0
        f[i, 13] = m4 / (sd**4) - 3.0 if sd > 0 else -3.0
        # spike fractions
        hi = mu + 2 * sd
        lo = mu - 2 * sd
        f[i, 14] = (xi > hi).mean()
        f[i, 15] = (xi < lo).mean()
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    Z = extract_features(X)  # (n, 16)
    # normalize features using training statistics
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    n, k = Z.shape
    assert k == N_FEAT
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            P = np.exp(logits)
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

    # save weights: magic, n_feat, n_classes, mu[16], sd[16], W[16*C], b[C]
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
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
    if (nw < 12 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 16 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], logits[256];  // C <= 256
    const int d = 64;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // compute features
        float sum = 0.0f, sum2 = 0.0f;
        float minv = 255.0f, maxv = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = xi[j];
            sum += v;
            sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mu_x = sum / d;
        float var = sum2 / d - mu_x * mu_x;
        float sd_x = var > 0 ? sqrtf(var) : 1.0f;

        feat[0] = mu_x;
        feat[1] = sd_x;
        feat[2] = maxv - minv;

        float diff[63], diff2[62];
        float max_d = -1e9, min_d = 1e9, sum_ad = 0.0f;
        for (int j = 0; j < 63; j++) {
            float v = xi[j+1] - xi[j];
            diff[j] = v;
            if (v > max_d) max_d = v;
            if (v < min_d) min_d = v;
            sum_ad += fabsf(v);
        }
        feat[3] = max_d;
        feat[4] = min_d;
        feat[5] = sum_ad / 63.0f;

        float max_d2 = -1e9, min_d2 = 1e9, sum_ad2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float v = diff[j+1] - diff[j];
            diff2[j] = v;
            if (v > max_d2) max_d2 = v;
            if (v < min_d2) min_d2 = v;
            sum_ad2 += fabsf(v);
        }
        feat[6] = max_d2;
        feat[7] = min_d2;
        feat[8] = sum_ad2 / 62.0f;

        int zc = 0;
        for (int j = 1; j < 63; j++)
            if (diff[j] * diff[j-1] < 0) zc++;
        feat[9] = zc / 63.0f;

        float xc[64], var_xc = 0.0f;
        for (int j = 0; j < d; j++) {
            xc[j] = xi[j] - mu_x;
            var_xc += xc[j] * xc[j];
        }
        if (var_xc > 0) {
            float ac1 = 0.0f, ac2 = 0.0f;
            for (int j = 1; j < d; j++) ac1 += xc[j] * xc[j-1];
            for (int j = 2; j < d; j++) ac2 += xc[j] * xc[j-2];
            feat[10] = ac1 / var_xc;
            feat[11] = ac2 / var_xc;
        } else {
            feat[10] = feat[11] = 0.0f;
        }

        float m3 = 0.0f, m4 = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = xc[j];
            m3 += v * v * v;
            m4 += v * v * v * v;
        }
        m3 /= d; m4 /= d;
        feat[12] = (sd_x > 0) ? m3 / (sd_x * sd_x * sd_x) : 0.0f;
        feat[13] = (sd_x > 0) ? m4 / (sd_x * sd_x * sd_x * sd_x) - 3.0f : -3.0f;

        float hi = mu_x + 2 * sd_x, lo = mu_x - 2 * sd_x;
        int n_hi = 0, n_lo = 0;
        for (int j = 0; j < d; j++) {
            if (xi[j] > hi) n_hi++;
            if (xi[j] < lo) n_lo++;
        }
        feat[14] = n_hi / 64.0f;
        feat[15] = n_lo / 64.0f;

        // normalize
        for (int f = 0; f < F; f++)
            feat[f] = (feat[f] - mu[f]) / sd[f];

        // linear logits
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < F; f++)
                s += feat[f] * W[(long)f * C + c];
            logits[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```