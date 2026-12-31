```hypothesis
featlin: Linear classifier on 16 handcrafted temporal features (mean, std, max, min, diff stats, autocorr, zero crossings, energy). Captures anomaly types (spike, level shift, freq change) with minimal compute. If dev accuracy < 0.97, features insufficient.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # 'FEAT'
F = 16  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(bytes_arr):
    """bytes_arr: (n, 64) uint8 -> (n, F) float32"""
    # dequantize: x = (byte/255)*8 - 4
    x = (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0  # (n,64)
    n = x.shape[0]
    feats = np.zeros((n, F), dtype=np.float32)
    # 0: mean
    feats[:,0] = x.mean(axis=1)
    # 1: std
    feats[:,1] = x.std(axis=1)
    # 2: max
    feats[:,2] = x.max(axis=1)
    # 3: min
    feats[:,3] = x.min(axis=1)
    # first differences
    dx = x[:,1:] - x[:,:-1]  # (n,63)
    # 4: mean abs diff
    feats[:,4] = np.abs(dx).mean(axis=1)
    # 5: std diff
    feats[:,5] = dx.std(axis=1)
    # 6: max diff
    feats[:,6] = dx.max(axis=1)
    # 7: min diff
    feats[:,7] = dx.min(axis=1)
    # second differences
    d2x = dx[:,1:] - dx[:,:-1]  # (n,62)
    # 8: mean abs 2nd diff
    feats[:,8] = np.abs(d2x).mean(axis=1)
    # 9: std 2nd diff
    feats[:,9] = d2x.std(axis=1)
    # autocorr lag 1
    xm = x - x.mean(axis=1, keepdims=True)
    num1 = (xm[:,:-1] * xm[:,1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-8
    feats[:,10] = num1 / den
    # autocorr lag 2
    num2 = (xm[:,:-2] * xm[:,2:]).sum(axis=1)
    feats[:,11] = num2 / den
    # zero crossings of xm
    sign = np.sign(xm)
    zc = ((sign[:,:-1] * sign[:,1:]) < 0).sum(axis=1)
    feats[:,12] = zc.astype(np.float32)
    # zero crossings of dx
    sign_dx = np.sign(dx)
    zc_dx = ((sign_dx[:,:-1] * sign_dx[:,1:]) < 0).sum(axis=1)
    feats[:,13] = zc_dx.astype(np.float32)
    # energy
    feats[:,14] = (x * x).mean(axis=1)
    # high freq energy
    feats[:,15] = (dx * dx).mean(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert X_bytes.shape[1] == 64

    rng = np.random.default_rng(SEED)
    Z = compute_features(X_bytes)  # (n, F)
    # normalize
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    n, k = Z.shape
    assert k == F

    # linear model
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
            # softmax gradient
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

    # pack weights
    out = struct.pack("<4i", MAGIC, F, C, 0)  # last 0 = no hidden layer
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

static void compute_features(const unsigned char *bytes, float *feats) {
    // dequantize: x = (byte/255)*8 - 4
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;

    // 0: mean
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    float mean = sum / 64.0f;
    feats[0] = mean;

    // 1: std
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; var += d * d; }
    feats[1] = sqrtf(var / 64.0f);

    // 2: max, 3: min
    float mx = x[0], mn = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] > mx) mx = x[i]; if (x[i] < mn) mn = x[i]; }
    feats[2] = mx; feats[3] = mn;

    // first differences
    float dx[63];
    for (int i = 0; i < 63; i++) dx[i] = x[i+1] - x[i];

    // 4: mean abs diff
    float sum_abs = 0.0f;
    for (int i = 0; i < 63; i++) sum_abs += fabsf(dx[i]);
    feats[4] = sum_abs / 63.0f;

    // 5: std diff
    float mean_dx = 0.0f;
    for (int i = 0; i < 63; i++) mean_dx += dx[i];
    mean_dx /= 63.0f;
    float var_dx = 0.0f;
    for (int i = 0; i < 63; i++) { float d = dx[i] - mean_dx; var_dx += d * d; }
    feats[5] = sqrtf(var_dx / 63.0f);

    // 6: max diff, 7: min diff
    float mx_dx = dx[0], mn_dx = dx[0];
    for (int i = 1; i < 63; i++) { if (dx[i] > mx_dx) mx_dx = dx[i]; if (dx[i] < mn_dx) mn_dx = dx[i]; }
    feats[6] = mx_dx; feats[7] = mn_dx;

    // second differences
    float d2x[62];
    for (int i = 0; i < 62; i++) d2x[i] = dx[i+1] - dx[i];

    // 8: mean abs 2nd diff
    sum_abs = 0.0f;
    for (int i = 0; i < 62; i++) sum_abs += fabsf(d2x[i]);
    feats[8] = sum_abs / 62.0f;

    // 9: std 2nd diff
    float mean_d2x = 0.0f;
    for (int i = 0; i < 62; i++) mean_d2x += d2x[i];
    mean_d2x /= 62.0f;
    float var_d2x = 0.0f;
    for (int i = 0; i < 62; i++) { float d = d2x[i] - mean_d2x; var_d2x += d * d; }
    feats[9] = sqrtf(var_d2x / 62.0f);

    // autocorr lag 1 and 2
    float xm[64];
    for (int i = 0; i < 64; i++) xm[i] = x[i] - mean;
    float num1 = 0.0f, num2 = 0.0f, den = 0.0f;
    for (int i = 0; i < 63; i++) { num1 += xm[i] * xm[i+1]; den += xm[i] * xm[i]; }
    den += xm[63] * xm[63];
    for (int i = 0; i < 62; i++) num2 += xm[i] * xm[i+2];
    feats[10] = num1 / (den + 1e-8f);
    feats[11] = num2 / (den + 1e-8f);

    // zero crossings of xm
    int zc = 0;
    for (int i = 0; i < 63; i++) if (xm[i] * xm[i+1] < 0) zc++;
    feats[12] = (float)zc;

    // zero crossings of dx
    zc = 0;
    for (int i = 0; i < 62; i++) if (dx[i] * dx[i+1] < 0) zc++;
    feats[13] = (float)zc;

    // energy
    float energy = 0.0f;
    for (int i = 0; i < 64; i++) energy += x[i] * x[i];
    feats[14] = energy / 64.0f;

    // high freq energy
    energy = 0.0f;
    for (int i = 0; i < 63; i++) energy += dx[i] * dx[i];
    feats[15] = energy / 63.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2], H = hd[3];
    if (H != 0) { fprintf(stderr, "hidden layer not supported\n"); return 3; }
    if (F != 16 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (F + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[16], norm[16], scores[256]; // C <= 256

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats);
        for (int j = 0; j < F; j++) norm[j] = (feats[j] - mu[j]) / sd[j];
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < F; j++) s += norm[j] * W[(long)j * C + c];
            scores[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```