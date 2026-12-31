```hypothesis
Family: anomfeat-linear — 16 hand-crafted features (mean, std, min, max, 1st/2nd diff stats, autocorrelations at lags 1/2/4/8, median) fed to a 2-class linear softmax. The anomalies (spike ±8σ, level shift +6σ, frequency change) manifest strongly in diff stats and autocorrelations, which raw byte linear models miss. Expect >0.975 dev accuracy at ~2000 insn/item. Failure if features are insufficiently discriminative or linear boundary inadequate.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 16
MAGIC = 0x4D4F4E41  # "ANOM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    Xf = X.astype(np.float32) / 255.0
    for i in range(n):
        x = Xf[i]
        f[i, 0] = x.mean()
        f[i, 1] = x.std()
        f[i, 2] = x.min()
        f[i, 3] = x.max()
        diff1 = x[1:] - x[:-1]
        f[i, 4] = diff1.mean()
        f[i, 5] = diff1.std()
        f[i, 6] = diff1.max()
        f[i, 7] = diff1.min()
        f[i, 8] = np.abs(diff1).max()
        diff2 = x[2:] - 2*x[1:-1] + x[:-2]
        f[i, 9] = np.abs(diff2).mean()
        f[i, 10] = np.abs(diff2).max()
        xc = x - x.mean()
        var = (xc * xc).mean()
        if var > 1e-8:
            f[i, 11] = (xc[:-1] * xc[1:]).mean() / var
            f[i, 12] = (xc[:-2] * xc[2:]).mean() / var
            f[i, 13] = (xc[:-4] * xc[4:]).mean() / var
            f[i, 14] = (xc[:-8] * xc[8:]).mean() / var
        else:
            f[i, 11:15] = 0.0
        f[i, 15] = np.median(x)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Z = extract_features(X_bytes)
    n, k = Z.shape
    assert k == N_FEAT
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    def softmax_grad(logits, y_true):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_true)), y_true] -= 1.0
        return (probs / len(y_true)).astype(np.float32)
    t = 0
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
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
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
    if (nw < 12 || hd[0] != 0x4D4F4E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 16 || C != 2 || nw != 12 + 4 * (n_feat * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 3);
    const float *b = W + n_feat * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], scores[2], xf[64], sorted[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) {
            xf[j] = xi[j] * (1.0f / 255.0f);
            sorted[j] = xf[j];
        }
        float sum = 0.0f, sum2 = 0.0f, min_v = xf[0], max_v = xf[0];
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v * v;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        feat[0] = mean; feat[1] = var > 0 ? sqrtf(var) : 0.0f; feat[2] = min_v; feat[3] = max_v;
        float d1_sum = 0.0f, d1_sum2 = 0.0f, d1_max = -1e9f, d1_min = 1e9f, d1_max_abs = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xf[j+1] - xf[j];
            d1_sum += d; d1_sum2 += d * d;
            if (d > d1_max) d1_max = d;
            if (d < d1_min) d1_min = d;
            float ad = d >= 0 ? d : -d;
            if (ad > d1_max_abs) d1_max_abs = ad;
        }
        float d1_mean = d1_sum / 63.0f;
        float d1_var = d1_sum2 / 63.0f - d1_mean * d1_mean;
        feat[4] = d1_mean; feat[5] = d1_var > 0 ? sqrtf(d1_var) : 0.0f;
        feat[6] = d1_max; feat[7] = d1_min; feat[8] = d1_max_abs;
        float d2_abs_sum = 0.0f, d2_max_abs = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = xf[j+2] - 2.0f * xf[j+1] + xf[j];
            float ad = d >= 0 ? d : -d;
            d2_abs_sum += ad;
            if (ad > d2_max_abs) d2_max_abs = ad;
        }
        feat[9] = d2_abs_sum / 62.0f; feat[10] = d2_max_abs;
        float xc[64], var_xc = 0.0f;
        for (int j = 0; j < 64; j++) { xc[j] = xf[j] - mean; var_xc += xc[j] * xc[j]; }
        var_xc /= 64.0f;
        if (var_xc > 1e-8f) {
            float ac1 = 0.0f, ac2 = 0.0f, ac4 = 0.0f, ac8 = 0.0f;
            for (int j = 0; j < 63; j++) ac1 += xc[j] * xc[j+1];
            for (int j = 0; j < 62; j++) ac2 += xc[j] * xc[j+2];
            for (int j = 0; j < 60; j++) ac4 += xc[j] * xc[j+4];
            for (int j = 0; j < 56; j++) ac8 += xc[j] * xc[j+8];
            feat[11] = ac1 / (63.0f * var_xc);
            feat[12] = ac2 / (62.0f * var_xc);
            feat[13] = ac4 / (60.0f * var_xc);
            feat[14] = ac8 / (56.0f * var_xc);
        } else {
            feat[11] = feat[12] = feat[13] = feat[14] = 0.0f;
        }
        for (int j = 1; j < 64; j++) {
            float key = sorted[j]; int k = j - 1;
            while (k >= 0 && sorted[k] > key) { sorted[k+1] = sorted[k]; k--; }
            sorted[k+1] = key;
        }
        feat[15] = (sorted[31] + sorted[32]) * 0.5f;
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < 16; j++) {
            float f = feat[j];
            scores[0] += f * W[j * 2 + 0];
            scores[1] += f * W[j * 2 + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```